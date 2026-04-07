"""
fill_firstname_and_trust_author.py

Does two things:

1. FILL FIRST NAME from title match
   For rows that have a last_name but no first_name and are not yet checked:
   look at other rows where the last_name matches exactly and the title fuzzy-matches.
   If all such rows agree on one unique first_name, fill it in
   (pink background on the first_name cell) and write 'auto-check'.

2. AUTO-CHECK trusted authors
   If an author (exact full_name match) already has >= MIN_TRUSTED_TITLES distinct
   titles that are checked or auto-checked, their remaining unchecked rows are
   marked 'auto-check' — we trust the name is correct.

Requires:
  pip install gspread rapidfuzz google-auth
"""

import gspread
from google.oauth2.service_account import Credentials
from rapidfuzz import fuzz, process
from collections import defaultdict

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

TITLE_COL      = "clean_title"
FIRST_NAME_COL = "first_name"
LAST_NAME_COL  = "last_name"
FULL_NAME_COL  = "full_name"
CHECK_COL      = "check"

# Part 1: title fuzzy match threshold (last_name must match exactly)
TITLE_FUZZY_THRESHOLD = 82

SKIP_CHECKED = False   # True  = only rows not yet checked (check column is empty)
                      # False = all rows with last_name but no first_name, regardless of check value

# Part 2: minimum number of distinct checked/auto-checked titles before
# an author's remaining rows are auto-checked
MIN_TRUSTED_TITLES = 2

PINK = {"red": 1.0, "green": 0.714, "blue": 0.757}

DRY_RUN = False

# ─────────────────────────────────────────────


def normalize(s: str) -> str:
    return str(s).strip().lower()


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

    for col in [TITLE_COL, FIRST_NAME_COL, LAST_NAME_COL, FULL_NAME_COL, CHECK_COL]:
        if col not in header:
            raise ValueError(f"Column '{col}' not found. Header: {header}")

    title_idx      = header.index(TITLE_COL)
    first_name_idx = header.index(FIRST_NAME_COL)
    last_name_idx  = header.index(LAST_NAME_COL)
    full_name_idx  = header.index(FULL_NAME_COL)
    check_idx      = header.index(CHECK_COL)

    print(f"Found {len(rows):,} data rows.")

    # ── Part 1: build lookup norm_last_name → list of (norm_title, first_name) ─
    # Only from rows that have both first and last name (complete author).
    # Grouped by last_name so we can filter cheaply before fuzzy title matching.
    lastname_to_entries: dict[str, list] = defaultdict(list)
    for row in rows:
        title      = row[title_idx].strip()
        first_name = row[first_name_idx].strip()
        last_name  = row[last_name_idx].strip()
        if title and first_name and last_name:
            lastname_to_entries[normalize(last_name)].append(
                (normalize(title), first_name)
            )

    # ── Part 1: find candidates ───────────────────────────────────────────────
    # Rows with last_name but no first_name, not yet checked.
    # For each candidate: exact last_name match, then fuzzy title match.
    part1_fills = []       # (sheet_row, first_name_to_fill)
    part1_ambiguous = []   # (sheet_row, title, last_name, conflicting_first_names)

    for i, row in enumerate(rows):
        title      = row[title_idx].strip()
        first_name = row[first_name_idx].strip()
        last_name  = row[last_name_idx].strip()
        check      = row[check_idx].strip()

        if not last_name or first_name:
            continue
        if SKIP_CHECKED and check in ("check", "auto-check"):
            continue

        entries = lastname_to_entries.get(normalize(last_name), [])
        if not entries:
            continue

        # Fuzzy match candidate title against all reference titles for this last_name
        ref_titles   = [norm_t for norm_t, _ in entries]
        ref_firstnames = [fn for _, fn in entries]

        matches = process.extract(
            normalize(title),
            ref_titles,
            scorer=fuzz.ratio,
            score_cutoff=TITLE_FUZZY_THRESHOLD,
        )
        # Collect first_names from all matching reference rows
        matched_indices = {idx for _, _, idx in matches}
        first_names = {ref_firstnames[idx] for idx in matched_indices}

        if len(first_names) == 1:
            part1_fills.append((i + 2, next(iter(first_names))))
        elif len(first_names) > 1:
            part1_ambiguous.append((i + 2, title, last_name, first_names))

    mode = "no first name, no check" if SKIP_CHECKED else "no first name (any check value)"
    print(f"\nPart 1 — rows where first name can be filled ({mode}): {len(part1_fills):,}")
    print(f"Part 1 — rows skipped (ambiguous first name): {len(part1_ambiguous):,}")

    if part1_fills:
        print("\nSample fills (up to 20):")
        for sheet_row, first_name in part1_fills[:20]:
            row = rows[sheet_row - 2]
            print(f"  Row {sheet_row:>6}: '{row[last_name_idx].strip()}'  →  first name: '{first_name}'  "
                  f"(title: '{row[title_idx].strip()}')")

    if part1_ambiguous:
        print("\nSample ambiguous (up to 50):")
        for sheet_row, title, last_name, first_names in part1_ambiguous[:50]:
            print(f"  Row {sheet_row:>6}: '{last_name}' on '{title}'  →  conflicting: {first_names}")

    # ── Part 2: count checked titles per author ───────────────────────────────
    # full_name → set of distinct titles that are checked or auto-checked
    author_checked_titles: dict[str, set] = defaultdict(set)
    for row in rows:
        full_name  = row[full_name_idx].strip()
        first_name = row[first_name_idx].strip()
        title      = row[title_idx].strip()
        check      = row[check_idx].strip()
        # Require first_name to be present — bare last names like "Grundtvig"
        # are not fully identified and should not become trusted authors
        if full_name and first_name and title and check in ("check", "auto-check"):
            author_checked_titles[full_name].add(normalize(title))

    trusted_authors = {
        name for name, titles in author_checked_titles.items()
        if len(titles) >= MIN_TRUSTED_TITLES
    }
    print(f"\nPart 2 — trusted authors (≥{MIN_TRUSTED_TITLES} checked titles): {len(trusted_authors):,}")

    # Rows for trusted authors that are not yet checked
    part2_rows = []
    for i, row in enumerate(rows):
        full_name = row[full_name_idx].strip()
        check     = row[check_idx].strip()
        if full_name in trusted_authors and check not in ("check", "auto-check"):
            part2_rows.append((i + 2, full_name))

    print(f"Part 2 — rows to auto-check: {len(part2_rows):,}")

    if part2_rows:
        print("\nSample (up to 20):")
        for sheet_row, full_name in part2_rows[:20]:
            print(f"  Row {sheet_row:>6}: '{full_name}'")

    # ── Dry run / write ───────────────────────────────────────────────────────
    total_writes = len(part1_fills) + len(part2_rows)
    if total_writes == 0:
        print("\nNothing to write.")
        return

    if DRY_RUN:
        print(f"\n[DRY RUN] Would update {total_writes:,} rows.")
        print("Set DRY_RUN = False to apply.")
        return

    # ── Part 1 writes: first_name value + check column ───────────────────────
    print(f"\nWriting Part 1 ({len(part1_fills):,} rows)...")

    cell_updates = []
    pink_requests = []

    for sheet_row, first_name in part1_fills:
        cell_updates.append(gspread.Cell(row=sheet_row, col=first_name_idx + 1, value=first_name))
        cell_updates.append(gspread.Cell(row=sheet_row, col=check_idx      + 1, value="auto-check"))
        pink_requests.append({
            "repeatCell": {
                "range": {
                    "sheetId":          ws.id,
                    "startRowIndex":    sheet_row - 1,
                    "endRowIndex":      sheet_row,
                    "startColumnIndex": first_name_idx,
                    "endColumnIndex":   first_name_idx + 1,
                },
                "cell": {"userEnteredFormat": {"backgroundColor": PINK}},
                "fields": "userEnteredFormat.backgroundColor",
            }
        })

    # ── Part 2 writes: check column only ─────────────────────────────────────
    for sheet_row, _ in part2_rows:
        cell_updates.append(gspread.Cell(row=sheet_row, col=check_idx + 1, value="auto-check"))

    CHUNK_SIZE = 500
    for i in range(0, len(cell_updates), CHUNK_SIZE):
        ws.update_cells(cell_updates[i : i + CHUNK_SIZE], value_input_option="RAW")
        print(f"  Values written: {min(i + CHUNK_SIZE, len(cell_updates)):,} / {len(cell_updates):,}")

    print("Applying pink background to Part 1 cells...")
    REQ_CHUNK = 1000
    for i in range(0, len(pink_requests), REQ_CHUNK):
        ws.spreadsheet.batch_update({"requests": pink_requests[i : i + REQ_CHUNK]})
        print(f"  Formatting applied: {min(i + REQ_CHUNK, len(pink_requests)):,} / {len(pink_requests):,}")

    print("\nDone.")


if __name__ == "__main__":
    main()
