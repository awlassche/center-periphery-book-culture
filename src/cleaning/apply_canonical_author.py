"""
apply_canonical_author.py

Reads long_titles_multi_author.csv (after you have filled 'y' in the
'canonical' column) and applies the chosen author to ALL nrs in each cluster.

For each cluster:
  - Finds the row marked canonical='y' → that author's full_name
  - Looks up first_name + last_name from any row in the sheet where
    full_name matches and first_name is filled (picks most common split)
  - Writes first_name and last_name to all nrs in the cluster
    that don't already match
  - If no first_name found: applies full_name as last_name only
  - Highlights changed cells in light orange

Requires:
  pip install gspread google-auth
"""

import csv
import gspread
from google.oauth2.service_account import Credentials
from collections import defaultdict, Counter

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

INPUT_CSV = "long_titles_multi_author_nrs_95_2.csv"

NR_COL         = "nr"
FIRST_NAME_COL = "first_name"
LAST_NAME_COL  = "last_name"
FULL_NAME_COL  = "full_name"

LIGHT_ORANGE = {"red": 1.0, "green": 0.812, "blue": 0.518}

DRY_RUN = False

# ─────────────────────────────────────────────


def main():
    # ── 1. Read CSV ───────────────────────────────────────────────────────────
    print(f"Reading '{INPUT_CSV}'...")

    # cluster_id → {"canonical_author": str, "all_nrs": set}
    clusters: dict[str, dict] = {}

    with open(INPUT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            cid       = row["cluster_id"].strip()
            author    = row["author"].strip()
            nrs_raw   = row["nrs"].strip()
            canonical = row.get("canonical", "").strip().lower()

            nrs = {n.strip() for n in nrs_raw.split("|") if n.strip()}

            if cid not in clusters:
                clusters[cid] = {"canonical_author": None, "all_nrs": set()}

            clusters[cid]["all_nrs"] |= nrs

            if canonical == "y":
                clusters[cid]["canonical_author"] = author

    valid = {cid: c for cid, c in clusters.items() if c["canonical_author"]}
    print(f"Clusters with a canonical marked: {len(valid):,}")
    print(f"Clusters without canonical (skipped): {len(clusters) - len(valid):,}")

    if not valid:
        print("Nothing to do. Mark 'y' in the canonical column and re-run.")
        return

    # ── 2. Connect and read sheet ─────────────────────────────────────────────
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

    for col in [NR_COL, FIRST_NAME_COL, LAST_NAME_COL, FULL_NAME_COL]:
        if col not in header:
            raise ValueError(f"Column '{col}' not found. Header: {header}")

    nr_idx         = header.index(NR_COL)
    first_name_idx = header.index(FIRST_NAME_COL)
    last_name_idx  = header.index(LAST_NAME_COL)
    full_name_idx  = header.index(FULL_NAME_COL)

    print(f"Found {len(rows):,} data rows.")

    # nr → (sheet_row, first_name, last_name, full_name)
    nr_to_row: dict[str, tuple] = {}
    # full_name → Counter of (first_name, last_name) splits (from rows with first_name filled)
    fullname_splits: dict[str, Counter] = defaultdict(Counter)

    for i, row in enumerate(rows):
        nr         = row[nr_idx].strip()
        first_name = row[first_name_idx].strip()
        last_name  = row[last_name_idx].strip()
        full_name  = row[full_name_idx].strip()

        if nr:
            nr_to_row[nr] = (i + 2, first_name, last_name, full_name)
        if full_name and first_name:
            fullname_splits[full_name][(first_name, last_name)] += 1

    # ── 3. Resolve canonical split for each cluster ───────────────────────────
    canonical_data: dict[str, tuple] = {}  # cid → (first_name, last_name)
    last_name_only: list[tuple] = []       # (cid, canonical_author) — no first_name found

    for cid, cluster in valid.items():
        canonical_author = cluster["canonical_author"]
        splits = fullname_splits.get(canonical_author)

        if not splits:
            # No row with first_name found — apply with last_name only
            last_name_only.append((cid, canonical_author))
            canonical_data[cid] = ("", canonical_author)
            continue

        best_first, best_last = splits.most_common(1)[0][0]
        canonical_data[cid] = (best_first, best_last)

    if last_name_only:
        print(f"\nClusters applied with last_name only ({len(last_name_only):,}) — no first_name found in sheet:")
        for cid, author in last_name_only:
            print(f"  Cluster {cid}: '{author}'")

    # ── 4. Build updates and unchanged ────────────────────────────────────────
    updates:   list[tuple] = []  # (sheet_row, nr, new_first, new_last, old_first, old_last, old_full)
    unchanged: list[tuple] = []  # (nr, first_name, last_name, full_name)

    for cid, cluster in valid.items():
        if cid not in canonical_data:
            continue
        new_first, new_last = canonical_data[cid]

        for nr in cluster["all_nrs"]:
            if nr not in nr_to_row:
                continue
            sheet_row, old_first, old_last, old_full = nr_to_row[nr]
            if old_first == new_first and old_last == new_last:
                unchanged.append((nr, old_first, old_last, old_full))
                continue
            updates.append((sheet_row, nr, new_first, new_last, old_first, old_last, old_full))

    print(f"\nRows to update:              {len(updates):,}")
    print(f"Rows already correct:        {len(unchanged):,}")

    if updates:
        print("\nSample updates (up to 20):")
        for sheet_row, nr, nf, nl, of, ol, ofull in updates[:20]:
            print(f"  nr={nr}  '{ofull}' ({of} | {ol})  →  ({nf} | {nl})")

    if DRY_RUN and unchanged:
        print(f"\nUnchanged rows (already have correct first_name + last_name, up to 100):")
        for nr, f, l, full in unchanged[:100]:
            print(f"  nr={nr}  full_name='{full}'  ({f} | {l})")

    if not updates:
        print("Nothing to write.")
        return

    if DRY_RUN:
        print(f"\n[DRY RUN] Would update {len(updates):,} rows.")
        print("Set DRY_RUN = False to apply.")
        return

    # ── 5. Write ──────────────────────────────────────────────────────────────
    print(f"\nWriting {len(updates):,} rows...")

    cell_updates = []
    format_requests = []

    for sheet_row, _, new_first, new_last, _, _, _ in updates:
        cell_updates.append(gspread.Cell(row=sheet_row, col=first_name_idx + 1, value=new_first))
        cell_updates.append(gspread.Cell(row=sheet_row, col=last_name_idx  + 1, value=new_last))

        for col_idx in [first_name_idx, last_name_idx]:
            format_requests.append({
                "repeatCell": {
                    "range": {
                        "sheetId":          ws.id,
                        "startRowIndex":    sheet_row - 1,
                        "endRowIndex":      sheet_row,
                        "startColumnIndex": col_idx,
                        "endColumnIndex":   col_idx + 1,
                    },
                    "cell": {"userEnteredFormat": {"backgroundColor": LIGHT_ORANGE}},
                    "fields": "userEnteredFormat.backgroundColor",
                }
            })

    CHUNK_SIZE = 500
    for i in range(0, len(cell_updates), CHUNK_SIZE):
        ws.update_cells(cell_updates[i : i + CHUNK_SIZE], value_input_option="RAW")
        print(f"  Values written: {min(i + CHUNK_SIZE, len(cell_updates)):,} / {len(cell_updates):,}")

    REQ_CHUNK = 1000
    print("Applying light orange background...")
    for i in range(0, len(format_requests), REQ_CHUNK):
        ws.spreadsheet.batch_update({"requests": format_requests[i : i + REQ_CHUNK]})
        print(f"  Formatting: {min(i + REQ_CHUNK, len(format_requests)):,} / {len(format_requests):,}")

    print("\nDone.")


if __name__ == "__main__":
    main()
