"""
autocheck_rare_titles.py

Marks rows as 'auto-check' when:
  - The title appears MAX_TITLE_COUNT times or fewer in the dataset
  - The row has no author
  - The row is not yet checked
  - No fuzzy near-duplicate of that title exists in the dataset

Requires:
  pip install gspread rapidfuzz numpy google-auth
"""

import gspread
import numpy as np
from google.oauth2.service_account import Credentials
from rapidfuzz import fuzz, process
from collections import Counter

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

TITLE_COL  = "title"
AUTHOR_COL = "full_name"
CHECK_COL  = "check"

MAX_TITLE_COUNT       = 300    # titles appearing this many times or fewer are candidates
FUZZY_THRESHOLD       = 88
MIN_PARTIAL_WORDS     = 3
TOKEN_MATCH_THRESHOLD = 85

DRY_RUN = True

# ─────────────────────────────────────────────


def normalize(title: str) -> str:
    return str(title).strip().lower()


def all_tokens_match(shorter: str, longer: str) -> bool:
    for st in shorter.lower().split():
        if not any(fuzz.ratio(st, lt) >= TOKEN_MATCH_THRESHOLD for lt in longer.lower().split()):
            return False
    return True


def is_partial_match(a: str, b: str) -> bool:
    tokens_a, tokens_b = a.split(), b.split()
    shorter, longer = (a, b) if len(tokens_a) <= len(tokens_b) else (b, a)
    return (
        len(shorter.split()) >= MIN_PARTIAL_WORDS
        and all_tokens_match(shorter, longer)
    )


def main():
    print("Connecting to Google Sheets...")
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    creds  = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
    gc     = gspread.authorize(creds)

    sh = gc.open_by_key(SPREADSHEET_ID)
    ws = sh.worksheet(SHEET_NAME)

    print(f"Reading sheet '{SHEET_NAME}'...")
    raw = ws.get_all_values()
    if not raw:
        print("Sheet is empty.")
        return

    header = raw[0]
    rows   = raw[1:]

    for col in [TITLE_COL, AUTHOR_COL, CHECK_COL]:
        if col not in header:
            raise ValueError(f"Column '{col}' not found. Header: {header}")

    title_idx  = header.index(TITLE_COL)
    author_idx = header.index(AUTHOR_COL)
    check_idx  = header.index(CHECK_COL)

    print(f"Found {len(rows):,} data rows.")

    # ── Title frequency map ───────────────────────────────────────────────────
    titles_raw   = [row[title_idx] for row in rows]
    title_counts = Counter(normalize(t) for t in titles_raw)

    # ── Collect candidates ────────────────────────────────────────────────────
    candidates = []
    for i, row in enumerate(rows):
        title  = row[title_idx].strip()
        author = row[author_idx].strip()
        check  = row[check_idx].strip()

        if not title:
            continue
        if title_counts[normalize(title)] > MAX_TITLE_COUNT:
            continue
        if author:
            continue
        if check in ("check", "auto-check"):
            continue

        candidates.append((i + 2, title))

    print(f"Candidate rows (title ≤{MAX_TITLE_COUNT}×, no author, not checked): {len(candidates):,}")

    if not candidates:
        print("Nothing to do.")
        return

    # ── Reference set: all unique titles ─────────────────────────────────────
    unique_titles = list({t.strip() for t in titles_raw if t.strip()})
    print(f"Unique titles to compare against: {len(unique_titles):,}")

    # ── Fuzzy matching ────────────────────────────────────────────────────────
    print(f"\nRunning fuzzy matching (threshold={FUZZY_THRESHOLD})...")

    BATCH_SIZE = 1000
    rows_to_mark = []
    rows_with_near_dupe = []

    for batch_start in range(0, len(candidates), BATCH_SIZE):
        batch        = candidates[batch_start : batch_start + BATCH_SIZE]
        batch_titles = [title for _, title in batch]

        matrix_ratio = process.cdist(
            batch_titles, unique_titles,
            scorer=fuzz.ratio,
            score_cutoff=FUZZY_THRESHOLD,
        )
        matrix_partial = process.cdist(
            batch_titles, unique_titles,
            scorer=fuzz.partial_ratio,
            score_cutoff=FUZZY_THRESHOLD,
        )

        for i, k in zip(*matrix_partial.nonzero()):
            if not is_partial_match(batch_titles[i], unique_titles[k]):
                matrix_partial[i, k] = 0

        matrix = np.maximum(matrix_ratio, matrix_partial)

        for j, (sheet_row, title) in enumerate(batch):
            row_scores = matrix[j]
            nonzero    = [(unique_titles[k], row_scores[k]) for k in row_scores.nonzero()[0]]
            near_dupes = [(t, s) for t, s in nonzero if normalize(t) != normalize(title)]

            if not near_dupes:
                rows_to_mark.append((sheet_row, title))
            else:
                best = max(near_dupes, key=lambda x: x[1])
                rows_with_near_dupe.append((sheet_row, title, best[0], best[1]))

        print(f"  Processed {min(batch_start + BATCH_SIZE, len(candidates)):,} / {len(candidates):,}...")

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\nRows to mark 'auto-check': {len(rows_to_mark):,}")
    print(f"Rows skipped (near-dupe found): {len(rows_with_near_dupe):,}")

    if rows_with_near_dupe:
        print("\nSample skipped — near-dupe found (showing up to 20):")
        for sheet_row, title, match, score in rows_with_near_dupe[:20]:
            print(f"  Row {sheet_row:>6}: '{title}'")
            print(f"           near-dupe: '{match}'  (score={score:.1f})")

    if not rows_to_mark:
        print("\nNothing to write.")
        return

    print("\nSample rows that would be marked — no near-dupe found (showing up to 20):")
    for sheet_row, title in rows_to_mark[:20]:
        print(f"  Row {sheet_row:>6}: '{title}'")

    # ── Write ─────────────────────────────────────────────────────────────────
    if DRY_RUN:
        print(f"\n[DRY RUN] Would write 'auto-check' to {len(rows_to_mark):,} cells.")
        print("Set DRY_RUN = False to apply.")
        return

    print(f"\nWriting 'auto-check' to {len(rows_to_mark):,} cells...")

    cell_updates = [
        gspread.Cell(row=sheet_row, col=check_idx + 1, value="auto-check")
        for sheet_row, _ in rows_to_mark
    ]

    CHUNK_SIZE = 500
    for i in range(0, len(cell_updates), CHUNK_SIZE):
        ws.update_cells(cell_updates[i : i + CHUNK_SIZE], value_input_option="RAW")
        print(f"  Written {min(i + CHUNK_SIZE, len(cell_updates)):,} / {len(cell_updates):,}")

    print("\nDone.")


if __name__ == "__main__":
    main()
