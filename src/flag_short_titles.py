"""
flag_short_titles.py

Colors the title cell for rows where:
  - The title is a single word
  - That word is fewer than 7 characters
  - The row has no author

Requires:
  pip install gspread google-auth

Setup:
  Same credentials.json and spreadsheet as the other scripts.
"""

import gspread
from google.oauth2.service_account import Credentials

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

TITLE_COL     = "title"
FULL_NAME_COL = "full_name"
CHECK_COL     = "check"

MAX_CHARS = 7    # title must have fewer than this many characters
COLOR = {"red": 1.0, "green": 1.0, "blue": 0.0}  # bright yellow

DRY_RUN = False  # True = print only, no writes. Set False to apply.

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

    for col in [TITLE_COL, FULL_NAME_COL, CHECK_COL]:
        if col not in header:
            raise ValueError(f"Column '{col}' not found. Header: {header}")

    title_idx     = header.index(TITLE_COL)
    full_name_idx = header.index(FULL_NAME_COL)
    check_idx     = header.index(CHECK_COL)

    print(f"Found {len(rows):,} data rows.")

    # ── Find matching rows ────────────────────────────────────────────────────
    to_flag = []
    for i, row in enumerate(rows):
        title     = row[title_idx].strip()
        full_name = row[full_name_idx].strip()

        if full_name:
            continue
        if row[check_idx].strip() in ("check", "auto-check"):
            continue
        if len(title.split()) == 1 and len(title) < MAX_CHARS:
            to_flag.append((i + 2, title))   # +2: header + 1-based

    print(f"\nRows to flag: {len(to_flag):,}")

    if not to_flag:
        print("Nothing to do.")
        return

    print("\nSample (up to 20):")
    for sheet_row, title in to_flag[:20]:
        print(f"  Row {sheet_row:>6}: '{title}'")

    if DRY_RUN:
        print(f"\n[DRY RUN] Would color {len(to_flag):,} title cells.")
        print("Set DRY_RUN = False to apply.")
        return

    # ── Apply color ───────────────────────────────────────────────────────────
    print(f"\nApplying color to {len(to_flag):,} cells...")

    format_requests = [
        {
            "repeatCell": {
                "range": {
                    "sheetId":          ws.id,
                    "startRowIndex":    sheet_row - 1,
                    "endRowIndex":      sheet_row,
                    "startColumnIndex": title_idx,
                    "endColumnIndex":   title_idx + 1,
                },
                "cell": {
                    "userEnteredFormat": {
                        "backgroundColor": COLOR
                    }
                },
                "fields": "userEnteredFormat.backgroundColor",
            }
        }
        for sheet_row, _ in to_flag
    ]

    CHUNK = 1000
    for i in range(0, len(format_requests), CHUNK):
        ws.spreadsheet.batch_update({"requests": format_requests[i : i + CHUNK]})
        print(f"  Applied: {min(i + CHUNK, len(format_requests)):,} / {len(format_requests):,}")

    print("\nDone.")


if __name__ == "__main__":
    main()
