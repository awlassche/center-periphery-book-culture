"""
extract_lastname_from_title.py

For rows without a last_name, checks if the beginning of the title contains
a known last name (taken from the last_name column elsewhere in the dataset).
If a match is found, fills in the last_name and highlights the cell purple.

Logic:
  1. Build a set of all known last names from the last_name column
  2. For each row with no last_name and no full_name:
     - Strip any leading honorific (Dr., Prof., etc.)
     - Extract the first word of the title
     - Strip possessive suffixes ('s, s) from it
     - Fuzzy-match against known last names
     - If exactly one match above threshold → fill last_name, color purple

Does NOT modify the title — run clean_title_prefix.py afterwards to remove
the prefix from the title.

Requires:
  pip install gspread rapidfuzz google-auth
"""

import re
import gspread
from google.oauth2.service_account import Credentials
from rapidfuzz import fuzz, process

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

TITLE_COL      = "title"
LAST_NAME_COL  = "last_name"
FULL_NAME_COL  = "full_name"
CHECK_COL      = "check"
CATEGORY_COL   = "category"

SKIP_CATEGORIES = {"journal", "almanac_calendar"}

# Honorifics to strip before extracting the candidate last name
HONORIFICS = ["Dr.", "Prof.", "Hr.", "Fru.", "Mag.", "Cand."]

# How similar the extracted word must be to a known last name (0–100)
MATCH_THRESHOLD = 100

PURPLE = {"red": 0.749, "green": 0.565, "blue": 0.988}

DRY_RUN = True

# ─────────────────────────────────────────────

HONORIFIC_RE = re.compile(
    r"^(?:" + "|".join(re.escape(h) for h in HONORIFICS) + r")\s+",
    re.IGNORECASE,
)
POSSESSIVE_RE = re.compile(r"['\u2019]?s$", re.IGNORECASE)


def extract_candidate(title: str) -> str | None:
    """
    Strip leading honorific, take the first word, strip possessive suffix.
    Returns the candidate string, or None if nothing useful remains.
    """
    t = HONORIFIC_RE.sub("", title).strip()
    if not t:
        return None
    first_word = t.split()[0]
    candidate = POSSESSIVE_RE.sub("", first_word).strip(".,;:")
    return candidate if len(candidate) >= 2 else None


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

    for col in [TITLE_COL, LAST_NAME_COL, FULL_NAME_COL, CHECK_COL, CATEGORY_COL]:
        if col not in header:
            raise ValueError(f"Column '{col}' not found. Header: {header}")

    title_idx      = header.index(TITLE_COL)
    last_name_idx  = header.index(LAST_NAME_COL)
    full_name_idx  = header.index(FULL_NAME_COL)
    check_idx      = header.index(CHECK_COL)
    category_idx   = header.index(CATEGORY_COL)

    print(f"Found {len(rows):,} data rows.")

    # ── Build known last names ────────────────────────────────────────────────
    known_last_names = list({
        row[last_name_idx].strip()
        for row in rows
        if row[last_name_idx].strip()
    })
    print(f"Known last names in dataset: {len(known_last_names):,}")

    # ── Find candidates and match ─────────────────────────────────────────────
    fills = []           # (sheet_row, matched_last_name, title, candidate_word)
    ambiguous = []       # (sheet_row, title, candidate_word, matches)
    no_match = 0

    for i, row in enumerate(rows):
        title     = row[title_idx].strip()
        last_name = row[last_name_idx].strip()
        full_name = row[full_name_idx].strip()
        check     = row[check_idx].strip()

        if row[category_idx].strip() in SKIP_CATEGORIES:
            continue
        if not title or last_name or full_name:
            continue
        if check in ("check", "auto-check"):
            continue

        candidate = extract_candidate(title)
        if not candidate:
            continue

        matches = process.extract(
            candidate,
            known_last_names,
            scorer=fuzz.ratio,
            score_cutoff=MATCH_THRESHOLD,
            limit=5,
        )

        if not matches:
            no_match += 1
            continue

        # Deduplicate by matched string
        unique_matches = list({m[0]: m for m in matches}.values())

        if len(unique_matches) == 1:
            fills.append((i + 2, unique_matches[0][0], title, candidate))
        else:
            ambiguous.append((i + 2, title, candidate, unique_matches))

    print(f"\nRows to fill last_name:          {len(fills):,}")
    print(f"Rows skipped — ambiguous match:  {len(ambiguous):,}")
    print(f"Rows skipped — no match found:   {no_match:,}")

    if fills:
        print("\nSample fills (up to 20):")
        for sheet_row, matched, title, candidate in fills[:20]:
            print(f"  Row {sheet_row:>6}: '{title}'")
            print(f"           extracted '{candidate}' → last_name: '{matched}'")

    if ambiguous:
        print("\nSample ambiguous (up to 10):")
        for sheet_row, title, candidate, matches in ambiguous[:10]:
            print(f"  Row {sheet_row:>6}: '{title}'  candidate='{candidate}'")
            print(f"           matches: {[(m[0], m[1]) for m in matches]}")

    if not fills:
        print("\nNothing to write.")
        return

    if DRY_RUN:
        print(f"\n[DRY RUN] Would fill {len(fills):,} last_name cells.")
        print("Set DRY_RUN = False to apply.")
        return

    # ── Write ─────────────────────────────────────────────────────────────────
    print(f"\nWriting {len(fills):,} last_name values...")

    cell_updates = [
        gspread.Cell(row=sheet_row, col=last_name_idx + 1, value=matched)
        for sheet_row, matched, _, _ in fills
    ]

    CHUNK_SIZE = 500
    for i in range(0, len(cell_updates), CHUNK_SIZE):
        ws.update_cells(cell_updates[i : i + CHUNK_SIZE], value_input_option="RAW")
        print(f"  Written {min(i + CHUNK_SIZE, len(cell_updates)):,} / {len(cell_updates):,}")

    print("Applying purple background...")
    format_requests = [
        {
            "repeatCell": {
                "range": {
                    "sheetId":          ws.id,
                    "startRowIndex":    sheet_row - 1,
                    "endRowIndex":      sheet_row,
                    "startColumnIndex": last_name_idx,
                    "endColumnIndex":   last_name_idx + 1,
                },
                "cell": {"userEnteredFormat": {"backgroundColor": PURPLE}},
                "fields": "userEnteredFormat.backgroundColor",
            }
        }
        for sheet_row, _, _, _ in fills
    ]

    REQ_CHUNK = 1000
    for i in range(0, len(format_requests), REQ_CHUNK):
        ws.spreadsheet.batch_update({"requests": format_requests[i : i + REQ_CHUNK]})
        print(f"  Formatting: {min(i + REQ_CHUNK, len(format_requests)):,} / {len(format_requests):,}")

    print("\nDone.")


if __name__ == "__main__":
    main()
