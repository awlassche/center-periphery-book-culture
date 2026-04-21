"""
clean_title_prefix.py

For rows where the title begins with the author's last name, removes that prefix.
Handles possessive variants common in historical Danish book ads:
  - "Andersen Eventyr"      → "Eventyr"
  - "Andersen's Eventyr"    → "Eventyr"
  - "Andersens Eventyr"     → "Eventyr"
  - "Andersen, Eventyr"     → "Eventyr"

Only removes the prefix if something remains — titles that are just the last name
alone are left untouched.

Requires:
  pip install gspread google-auth
"""

import re
import gspread
from google.oauth2.service_account import Credentials

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

TITLE_COL     = "title"
LAST_NAME_COL = "last_name"

# Honorific prefixes that may appear before the last name in the title
HONORIFICS = ["Dr.", "Prof.", "Hr.", "Fru.", "Mag.", "Cand."]

YELLOW = {"red": 1.0, "green": 1.0, "blue": 0.0}

DRY_RUN = False

# ─────────────────────────────────────────────


def make_prefix_pattern(last_name: str) -> re.Pattern:
    """
    Matches last_name at the start of a title, followed by optional possessive
    suffixes ('s, s) and optional punctuation/whitespace.
    Word boundary after the suffix prevents matching inside longer words.
    """
    honorific_pattern = (
        r"(?:(?:" + "|".join(re.escape(h) for h in HONORIFICS) + r")\s+)?"
        if HONORIFICS else r""
    )
    return re.compile(
        r"^" + honorific_pattern + re.escape(last_name) + r"['\u2019]?s?\b[,.\s]*",
        re.IGNORECASE,
    )


def clean_title(title: str, last_name: str) -> str | None:
    """
    Returns the cleaned title if the prefix was removed, or None if no match
    or nothing would remain after removal.
    """
    pattern = make_prefix_pattern(last_name)
    cleaned = pattern.sub("", title).strip()
    if cleaned and cleaned.lower() != title.lower():
        return cleaned[0].upper() + cleaned[1:]
    return None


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

    for col in [TITLE_COL, LAST_NAME_COL]:
        if col not in header:
            raise ValueError(f"Column '{col}' not found. Header: {header}")

    title_idx     = header.index(TITLE_COL)
    last_name_idx = header.index(LAST_NAME_COL)

    print(f"Found {len(rows):,} data rows.")

    # ── Find rows to clean ────────────────────────────────────────────────────
    updates = []   # (sheet_row, old_title, new_title)

    for i, row in enumerate(rows):
        title     = row[title_idx].strip()
        last_name = row[last_name_idx].strip()

        if not title or not last_name:
            continue

        cleaned = clean_title(title, last_name)
        if cleaned:
            updates.append((i + 2, title, cleaned))

    print(f"\nTitles to clean: {len(updates):,}")

    if updates:
        print("\nSample (up to 20):")
        for sheet_row, old, new in updates[:20]:
            print(f"  Row {sheet_row:>6}: '{old}'  →  '{new}'")

    if not updates:
        print("Nothing to do.")
        return

    if DRY_RUN:
        print(f"\n[DRY RUN] Would update {len(updates):,} title cells.")
        print("Set DRY_RUN = False to apply.")
        return

    # ── Write ─────────────────────────────────────────────────────────────────
    print(f"\nWriting {len(updates):,} cleaned titles...")

    cell_updates = [
        gspread.Cell(row=sheet_row, col=title_idx + 1, value=new_title)
        for sheet_row, _, new_title in updates
    ]

    CHUNK_SIZE = 500
    for i in range(0, len(cell_updates), CHUNK_SIZE):
        ws.update_cells(cell_updates[i : i + CHUNK_SIZE], value_input_option="RAW")
        print(f"  Written {min(i + CHUNK_SIZE, len(cell_updates)):,} / {len(cell_updates):,}")

    print("Applying yellow background...")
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
                "cell": {"userEnteredFormat": {"backgroundColor": YELLOW}},
                "fields": "userEnteredFormat.backgroundColor",
            }
        }
        for sheet_row, _, _ in updates
    ]

    REQ_CHUNK = 1000
    for i in range(0, len(format_requests), REQ_CHUNK):
        ws.spreadsheet.batch_update({"requests": format_requests[i : i + REQ_CHUNK]})
        print(f"  Formatting: {min(i + REQ_CHUNK, len(format_requests)):,} / {len(format_requests):,}")

    print("\nDone.")


if __name__ == "__main__":
    main()
