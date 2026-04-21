"""
autocheck_frequent_authors.py

Auto-checks rows whose author appears more than MIN_OCCURRENCES times in the
dataset (counting both checked and unchecked rows), but whose own check column
is still empty.

Matching is on full_name (covers "First Last" as well as bare "Last" entries).

Requires:
  pip install gspread google-auth
"""

import gspread
from google.oauth2.service_account import Credentials
from collections import Counter

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

FULL_NAME_COL = "full_name"
CHECK_COL     = "check"

MIN_OCCURRENCES = 3   # author must appear MORE than this many times

DRY_RUN = False

# ─────────────────────────────────────────────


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

    for col in [FULL_NAME_COL, CHECK_COL]:
        if col not in header:
            raise ValueError(f"Column '{col}' not found. Header: {header}")

    full_name_idx = header.index(FULL_NAME_COL)
    check_idx     = header.index(CHECK_COL)

    print(f"Found {len(rows):,} data rows.")

    # ── Count total occurrences of each full_name (checked + unchecked) ───────
    full_name_counts: Counter = Counter()
    for row in rows:
        full_name = row[full_name_idx].strip()
        if full_name:
            full_name_counts[full_name] += 1

    frequent = {name for name, count in full_name_counts.items() if count > MIN_OCCURRENCES}
    print(f"Authors appearing more than {MIN_OCCURRENCES} times: {len(frequent):,}")

    # ── Find unchecked rows for frequent authors ───────────────────────────────
    to_update = []  # (sheet_row, full_name)
    for i, row in enumerate(rows):
        full_name = row[full_name_idx].strip()
        check     = row[check_idx].strip()
        if full_name in frequent and check not in ("check", "auto-check"):
            to_update.append((i + 2, full_name))

    print(f"Unchecked rows to auto-check: {len(to_update):,}")

    if to_update:
        print("\nSample (up to 20):")
        for sheet_row, full_name in to_update[:20]:
            print(f"  Row {sheet_row:>6}: '{full_name}'  (total occurrences: {full_name_counts[full_name]})")

    if not to_update:
        print("Nothing to write.")
        return

    if DRY_RUN:
        print(f"\n[DRY RUN] Would auto-check {len(to_update):,} rows.")
        print("Set DRY_RUN = False to apply.")
        return

    # ── Write ─────────────────────────────────────────────────────────────────
    print(f"\nWriting {len(to_update):,} rows...")

    cell_updates = [
        gspread.Cell(row=sheet_row, col=check_idx + 1, value="auto-check")
        for sheet_row, _ in to_update
    ]

    CHUNK_SIZE = 500
    for i in range(0, len(cell_updates), CHUNK_SIZE):
        ws.update_cells(cell_updates[i : i + CHUNK_SIZE], value_input_option="RAW")
        print(f"  Written: {min(i + CHUNK_SIZE, len(cell_updates)):,} / {len(cell_updates):,}")

    print("\nDone.")


if __name__ == "__main__":
    main()
