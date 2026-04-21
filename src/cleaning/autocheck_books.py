"""
autocheck_books.py

Marks book rows as 'auto-check' in Google Sheets when:
  - The title appears exactly once in the dataset
  - The author field is empty
  - No fuzzy near-duplicate of that title exists in the dataset
  - The 'check' cell is currently empty (never overwrites existing values)

Requires:
  pip install gspread rapidfuzz numpy google-auth

Setup:
  1. Create a Google Cloud service account and download credentials.json
  2. Share your Google Sheet with the service account email
  3. Fill in the CONFIG section below
"""

import gspread
import numpy as np
from google.oauth2.service_account import Credentials
from rapidfuzz import fuzz, process
from collections import Counter

# ─────────────────────────────────────────────
# CONFIG — edit these before running
# ─────────────────────────────────────────────

CREDENTIALS_FILE = "../../credentials.json"   # Path to your service account JSON
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"  # From the sheet URL
SHEET_NAME       = "books_only_with_split_author_names"             # Exact tab name

TITLE_COL  = "title"   # Column header name for book titles
AUTHOR_COL = "full_name"  # Column header name for authors
CHECK_COL  = "check"   # Column header name for the check column

FUZZY_THRESHOLD      = 88  # 0–100: raise to be stricter, lower to catch more near-dupes
                            # Recommended starting range: 85–92
MIN_PARTIAL_WORDS    = 3   # For partial-ratio matches: the SHORTER of the two titles must
                            # have at least this many words. Prevents a single word like
                            # 'Dandse' from matching a long title that contains it.
TOKEN_MATCH_THRESHOLD = 85  # When verifying a partial match, each token of the shorter
                             # title must fuzzy-match at least one token of the longer title
                             # at this score or above.

DRY_RUN = False         # True = only prints what would happen, no writes to sheet
                        # Set to False once you're happy with the results

# ─────────────────────────────────────────────

def normalize(title: str) -> str:
    """Lowercase + strip for consistent comparison."""
    return str(title).strip().lower()


def all_tokens_match(shorter: str, longer: str) -> bool:
    """
    Returns True if every token of `shorter` fuzzy-matches at least one
    token of `longer` at TOKEN_MATCH_THRESHOLD or above.
    Used to verify partial-ratio hits: ensures a match like 'Dandse' inside
    a long title doesn't qualify, but a genuine title extension does.
    """
    shorter_tokens = shorter.lower().split()
    longer_tokens  = longer.lower().split()
    for st in shorter_tokens:
        if not any(fuzz.ratio(st, lt) >= TOKEN_MATCH_THRESHOLD for lt in longer_tokens):
            return False
    return True


def get_column_letter(col_index: int) -> str:
    """Convert 0-based column index to A1 notation letter (A, B, ..., Z, AA, ...)."""
    result = ""
    col_index += 1  # 1-based
    while col_index:
        col_index, remainder = divmod(col_index - 1, 26)
        result = chr(65 + remainder) + result
    return result


def main():
    # ── 1. Connect to Google Sheets ──────────────────────────────────────────
    print("Connecting to Google Sheets...")
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    creds = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
    gc = gspread.authorize(creds)

    sh = gc.open_by_key(SPREADSHEET_ID)
    ws = sh.worksheet(SHEET_NAME)

    print(f"Reading sheet '{SHEET_NAME}'...")
    raw = ws.get_all_values()
    if not raw:
        print("Sheet appears to be empty.")
        return

    header = raw[0]
    rows   = raw[1:]

    # Validate columns exist
    for col in [TITLE_COL, AUTHOR_COL, CHECK_COL]:
        if col not in header:
            raise ValueError(
                f"Column '{col}' not found in sheet header.\n"
                f"Header found: {header}"
            )

    title_idx  = header.index(TITLE_COL)
    author_idx = header.index(AUTHOR_COL)
    check_idx  = header.index(CHECK_COL)
    check_col_letter = get_column_letter(check_idx)

    print(f"Found {len(rows):,} data rows.")
    print(f"Check column → '{check_col_letter}' ('{CHECK_COL}')")

    # ── 2. Build title and author frequency maps ──────────────────────────────
    titles_raw   = [row[title_idx] for row in rows]
    title_counts = Counter(normalize(t) for t in titles_raw)
    author_counts = Counter(
        normalize(row[author_idx]) for row in rows if row[author_idx].strip()
    )

    # ── 3. Collect candidate rows ─────────────────────────────────────────────
    # Group A: singleton title + no author + empty check
    # Group B: singleton title + has author + singleton author + empty check
    candidates = []  # (row_number_in_sheet, title_string)
    count_a = 0
    count_b = 0
    for i, row in enumerate(rows):
        title  = row[title_idx].strip()
        author = row[author_idx].strip()
        check  = row[check_idx].strip()

        if not title:
            continue
        if title_counts[normalize(title)] != 1:
            continue
        if check:      # already has a value — never overwrite
            continue

        if not author:
            candidates.append((i + 2, title))
            count_a += 1
        elif author_counts[normalize(author)] == 1:
            candidates.append((i + 2, title))
            count_b += 1

    print(f"\nCandidate rows (singleton title, no author, empty check):            {count_a:,}")
    print(f"Candidate rows (singleton title, singleton author, empty check):     {count_b:,}")
    print(f"Total candidates:                                                     {len(candidates):,}")

    if not candidates:
        print("Nothing to do.")
        return

    # ── 4. Build reference set of all unique titles ───────────────────────────
    # We compare each candidate against every other unique title in the dataset
    unique_titles = list({t.strip() for t in titles_raw if t.strip()})
    print(f"Unique titles to compare against: {len(unique_titles):,}")

    # ── 5. Fuzzy matching ────────────────────────────────────────────────────
    # Two scorers:
    #   fuzz.ratio         — edit distance, catches OCR errors between similar-length titles
    #   fuzz.partial_ratio — catches one title being a genuine extension of another,
    #                        but only accepted if: the shorter title has >= MIN_PARTIAL_WORDS
    #                        words AND all its tokens fuzzy-match tokens in the longer title
    print(f"\nRunning fuzzy matching (threshold={FUZZY_THRESHOLD})...")

    # Compute pairwise scores in batches to keep memory reasonable.
    # cdist sets scores below score_cutoff to 0, so nonzero = near-dupe found.
    BATCH_SIZE = 1000
    rows_to_mark = []
    rows_with_near_dupe = []

    for batch_start in range(0, len(candidates), BATCH_SIZE):
        batch = candidates[batch_start : batch_start + BATCH_SIZE]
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

        # Post-filter partial matches: verify the token rule.
        # Only runs for pairs already above threshold — typically a small subset.
        for i, k in zip(*matrix_partial.nonzero()):
            cand   = batch_titles[i]
            ref    = unique_titles[k]
            tokens_cand = cand.split()
            tokens_ref  = ref.split()
            shorter, longer = (
                (cand, ref) if len(tokens_cand) <= len(tokens_ref) else (ref, cand)
            )
            if len(shorter.split()) < MIN_PARTIAL_WORDS or not all_tokens_match(shorter, longer):
                matrix_partial[i, k] = 0

        # Take element-wise max: a pair is a near-dupe if either scorer flags it
        matrix = np.maximum(matrix_ratio, matrix_partial)

        for j, (sheet_row, title) in enumerate(batch):
            row_scores = matrix[j]
            # The title itself will score 100 — ignore that self-match.
            # Any other nonzero score means a near-dupe exists.
            nonzero = [(unique_titles[k], row_scores[k]) for k in row_scores.nonzero()[0]]
            near_dupes = [(t, s) for t, s in nonzero if normalize(t) != normalize(title)]

            if not near_dupes:
                rows_to_mark.append((sheet_row, title))
            else:
                best = max(near_dupes, key=lambda x: x[1])
                rows_with_near_dupe.append((sheet_row, title, best[0], best[1]))

        print(f"  Processed {min(batch_start + BATCH_SIZE, len(candidates)):,} / {len(candidates):,} candidates...")

    # ── 6. Report ────────────────────────────────────────────────────────────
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

    # ── 7. Write to sheet ────────────────────────────────────────────────────
    if DRY_RUN:
        print(f"\n[DRY RUN] Would write 'auto-check' to {len(rows_to_mark):,} cells.")
        print("\nSample rows that would be marked — no near-dupe found (showing up to 20):")
        for sheet_row, title in rows_to_mark[:20]:
            print(f"  Row {sheet_row:>6}: '{title}'")
        print("\nSet DRY_RUN = False to apply changes.")
    else:
        print(f"\nWriting 'auto-check' to {len(rows_to_mark):,} cells in column '{check_col_letter}'...")

        # Build batch update payload — one request per cell
        # (gspread batch_update takes A1 notation ranges)
        cell_updates = [
            gspread.Cell(row=sheet_row, col=check_idx + 1, value="auto-check")
            for sheet_row, _ in rows_to_mark
        ]

        # Write in chunks to avoid hitting API limits
        CHUNK_SIZE = 500
        for i in range(0, len(cell_updates), CHUNK_SIZE):
            chunk = cell_updates[i : i + CHUNK_SIZE]
            ws.update_cells(chunk, value_input_option="RAW")
            print(f"  Written {min(i + CHUNK_SIZE, len(cell_updates)):,} / {len(cell_updates):,}")

        print("\nDone.")


if __name__ == "__main__":
    main()
