"""
fill_author_from_dupe.py

For rows with no author and no check value, looks for a fuzzy-matching title
in the dataset that DOES have an author. If exactly one unique author is found
across all matches, fills first_name and last_name (highlighted pink) so a human
can quickly verify.

Rules:
  - Only fills if there is exactly ONE unique (first_name, last_name) among matches
    (ambiguous = multiple different authors → skipped)
  - Never overwrites existing values
  - Pink background flags the cell as auto-filled, not manually verified

Requires:
  pip install gspread rapidfuzz numpy google-auth

Setup:
  1. Use the same credentials.json and spreadsheet as autocheck_books.py
  2. Fill in the CONFIG section below
"""

import gspread
import numpy as np
from google.oauth2.service_account import Credentials
from rapidfuzz import fuzz, process
from collections import defaultdict

# ─────────────────────────────────────────────
# CONFIG — edit these before running
# ─────────────────────────────────────────────

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

TITLE_COL      = "clean_title"
FIRST_NAME_COL = "first_name"
LAST_NAME_COL  = "last_name"
FULL_NAME_COL  = "full_name"   # used to detect whether a row already has an author
CHECK_COL      = "check"
CATEGORY_COL   = "category"

SKIP_CATEGORIES = {"almanac_calendar", "journal"}

SKIP_CHECKED = False   # True  = only rows not yet checked (check column is empty)
                      # False = all rows without an author, regardless of check value

FUZZY_THRESHOLD       = 84   # same meaning as in autocheck_books.py
MIN_PARTIAL_WORDS     = 3    # shorter title must have >= this many words for partial match
TOKEN_MATCH_THRESHOLD = 85   # per-token match threshold when verifying partial matches

PINK = {"red": 1.0, "green": 0.714, "blue": 0.757}  # RGB(255, 182, 193)

DRY_RUN = False   # True = print only, no writes. Set False to apply.

# ─────────────────────────────────────────────


def normalize(title: str) -> str:
    return str(title).strip().lower()


def all_tokens_match(shorter: str, longer: str) -> bool:
    """All tokens of `shorter` must fuzzy-match at least one token of `longer`."""
    for st in shorter.lower().split():
        if not any(fuzz.ratio(st, lt) >= TOKEN_MATCH_THRESHOLD for lt in longer.lower().split()):
            return False
    return True


def is_partial_match(a: str, b: str) -> bool:
    """Check whether a partial-ratio hit passes the token rule."""
    tokens_a, tokens_b = a.split(), b.split()
    if len(tokens_a) <= len(tokens_b):
        shorter, longer = a, b
    else:
        shorter, longer = b, a
    return (
        len(shorter.split()) >= MIN_PARTIAL_WORDS
        and all_tokens_match(shorter, longer)
    )


def get_column_letter(col_index: int) -> str:
    result = ""
    col_index += 1
    while col_index:
        col_index, remainder = divmod(col_index - 1, 26)
        result = chr(65 + remainder) + result
    return result


def main():
    # ── 1. Connect ────────────────────────────────────────────────────────────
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

    for col in [TITLE_COL, FIRST_NAME_COL, LAST_NAME_COL, FULL_NAME_COL, CHECK_COL, CATEGORY_COL]:
        if col not in header:
            raise ValueError(f"Column '{col}' not found. Header: {header}")

    title_idx      = header.index(TITLE_COL)
    first_name_idx = header.index(FIRST_NAME_COL)
    last_name_idx  = header.index(LAST_NAME_COL)
    full_name_idx  = header.index(FULL_NAME_COL)
    check_idx      = header.index(CHECK_COL)
    category_idx   = header.index(CATEGORY_COL)

    print(f"Found {len(rows):,} data rows.")

    # ── 2. Build author map: normalized_title → set of (first, last) ──────────
    # Only from rows that have a known author.
    authored: dict[str, set] = defaultdict(set)
    for row in rows:
        full_name  = row[full_name_idx].strip()
        first_name = row[first_name_idx].strip()
        last_name  = row[last_name_idx].strip()
        title      = row[title_idx].strip()
        if full_name and title:
            authored[normalize(title)].add((first_name, last_name))

    authored_unique_titles = list(authored.keys())
    print(f"Unique titled with a known author: {len(authored_unique_titles):,}")

    # ── 3. Collect candidates: no author, no check ────────────────────────────
    candidates = []
    for i, row in enumerate(rows):
        title     = row[title_idx].strip()
        full_name = row[full_name_idx].strip()
        check     = row[check_idx].strip()
        if row[category_idx].strip() in SKIP_CATEGORIES:
            continue
        if title and not full_name:
            if SKIP_CHECKED and check:
                continue
            candidates.append((i + 2, title))  # +2: header + 1-based

    mode = "no author, no check" if SKIP_CHECKED else "no author (any check value)"
    print(f"Candidate rows ({mode}): {len(candidates):,}")
    if not candidates:
        print("Nothing to do.")
        return

    # ── 4. Fuzzy match each candidate against authored titles ─────────────────
    print(f"\nRunning fuzzy matching (threshold={FUZZY_THRESHOLD})...")

    BATCH_SIZE = 1000
    # result: (sheet_row, candidate_title, first_name, last_name, matched_title)
    fills = []
    skipped_ambiguous = []
    skipped_no_match  = []

    for batch_start in range(0, len(candidates), BATCH_SIZE):
        batch       = candidates[batch_start : batch_start + BATCH_SIZE]
        batch_titles = [title for _, title in batch]

        matrix_ratio = process.cdist(
            batch_titles, authored_unique_titles,
            scorer=fuzz.ratio,
            score_cutoff=FUZZY_THRESHOLD,
        )
        matrix_partial = process.cdist(
            batch_titles, authored_unique_titles,
            scorer=fuzz.partial_ratio,
            score_cutoff=FUZZY_THRESHOLD,
        )

        # Post-filter partial matches with token rule
        for i, k in zip(*matrix_partial.nonzero()):
            if not is_partial_match(batch_titles[i], authored_unique_titles[k]):
                matrix_partial[i, k] = 0

        matrix = np.maximum(matrix_ratio, matrix_partial)

        for j, (sheet_row, title) in enumerate(batch):
            row_scores = matrix[j]
            # Collect all authored titles that matched
            matched_norm_titles = [
                authored_unique_titles[k]
                for k in row_scores.nonzero()[0]
                if authored_unique_titles[k] != normalize(title)  # exclude self
            ]
            # Also check exact self-match (title exists with an author elsewhere)
            if normalize(title) in authored:
                matched_norm_titles.append(normalize(title))

            if not matched_norm_titles:
                skipped_no_match.append((sheet_row, title))
                continue

            # Gather all (first, last) pairs across all matched titles
            all_authors: set[tuple] = set()
            for norm_t in matched_norm_titles:
                all_authors |= authored[norm_t]

            if len(all_authors) > 1:
                skipped_ambiguous.append((sheet_row, title, all_authors))
                continue

            first, last = next(iter(all_authors))
            best_match_title = matched_norm_titles[0]
            fills.append((sheet_row, title, first, last, best_match_title))

        print(f"  Processed {min(batch_start + BATCH_SIZE, len(candidates)):,} / {len(candidates):,}...")

    # ── 5. Report ─────────────────────────────────────────────────────────────
    print(f"\nRows to fill with author: {len(fills):,}")
    print(f"Skipped — ambiguous (multiple authors): {len(skipped_ambiguous):,}")
    print(f"Skipped — no match found: {len(skipped_no_match):,}")

    if fills:
        print("\nSample fills (up to 20):")
        for sheet_row, title, first, last, matched in fills[:20]:
            print(f"  Row {sheet_row:>6}: '{title}'")
            print(f"           → {first} {last}  (matched: '{matched}')")

    if skipped_ambiguous:
        print("\nSample ambiguous rows (up to 10):")
        for sheet_row, title, authors in skipped_ambiguous[:10]:
            print(f"  Row {sheet_row:>6}: '{title}'  — authors found: {authors}")

    if not fills:
        print("\nNothing to write.")
        return

    # ── 6. Write ──────────────────────────────────────────────────────────────
    if DRY_RUN:
        print(f"\n[DRY RUN] Would fill {len(fills):,} rows with author name + pink background.")
        print("Set DRY_RUN = False to apply.")
        return

    print(f"\nWriting {len(fills):,} rows...")

    # Build cell value updates
    cell_updates = []
    for sheet_row, _, first, last, _ in fills:
        cell_updates.append(gspread.Cell(row=sheet_row, col=first_name_idx + 1, value=first))
        cell_updates.append(gspread.Cell(row=sheet_row, col=last_name_idx  + 1, value=last))
        cell_updates.append(gspread.Cell(row=sheet_row, col=check_idx      + 1, value="auto-check"))

    CHUNK_SIZE = 500
    for i in range(0, len(cell_updates), CHUNK_SIZE):
        ws.update_cells(cell_updates[i : i + CHUNK_SIZE], value_input_option="RAW")
        print(f"  Values written: {min(i + CHUNK_SIZE, len(cell_updates)):,} / {len(cell_updates):,}")

    # Build pink background formatting requests (one per cell)
    print("Applying pink background...")
    format_requests = []
    for sheet_row, _, _, _, _ in fills:
        for col_idx in [first_name_idx, last_name_idx]:
            format_requests.append({
                "repeatCell": {
                    "range": {
                        "sheetId": ws.id,
                        "startRowIndex": sheet_row - 1,   # 0-based
                        "endRowIndex":   sheet_row,
                        "startColumnIndex": col_idx,
                        "endColumnIndex":   col_idx + 1,
                    },
                    "cell": {
                        "userEnteredFormat": {
                            "backgroundColor": PINK
                        }
                    },
                    "fields": "userEnteredFormat.backgroundColor",
                }
            })

    # Batch all formatting in chunks of 1000 requests
    REQ_CHUNK = 1000
    for i in range(0, len(format_requests), REQ_CHUNK):
        ws.spreadsheet.batch_update({"requests": format_requests[i : i + REQ_CHUNK]})
        print(f"  Formatting applied: {min(i + REQ_CHUNK, len(format_requests)):,} / {len(format_requests):,}")

    print("\nDone.")


if __name__ == "__main__":
    main()
