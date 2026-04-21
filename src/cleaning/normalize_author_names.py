"""
normalize_author_names.py

Reads the author_name_clusters CSV (after you have filled 'y' in the
'canonical' column) and normalises author name variants:
  - The row marked canonical='y' gives the target name for the cluster
  - All other rows in the cluster have their first_name + last_name updated
    to match the canonical author
  - Uses the 'nrs' column to find rows directly (no full-sheet scan)
  - Highlights changed cells in yellow

The canonical first_name / last_name are looked up from rows in the sheet
that already have the canonical full_name + a filled first_name.
If no such row exists, the canonical full_name is applied as last_name only.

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

INPUT_CSV = "author_name_clusters_88_7.csv"

NR_COL         = "nr"
FIRST_NAME_COL = "first_name"
LAST_NAME_COL  = "last_name"
FULL_NAME_COL  = "full_name"

YELLOW = {"red": 1.0, "green": 1.0, "blue": 0.0}

DRY_RUN = False

# ─────────────────────────────────────────────


def main():
    # ── 1. Read CSV ───────────────────────────────────────────────────────────
    print(f"Reading '{INPUT_CSV}'...")

    # cluster_id → {"canonical": str, "variants": {name: [nrs]}}
    clusters: dict[str, dict] = {}

    with open(INPUT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            cid       = row["cluster_id"].strip()
            name      = row["name"].strip()
            nrs_raw   = row["nrs"].strip()
            canonical = row.get("canonical", "").strip().lower()

            nrs = [n.strip() for n in nrs_raw.split("|") if n.strip()]

            if cid not in clusters:
                clusters[cid] = {"canonical": None, "variants": {}}

            clusters[cid]["variants"][name] = nrs

            if canonical == "y":
                clusters[cid]["canonical"] = name

    valid = {cid: c for cid, c in clusters.items() if c["canonical"]}
    print(f"Clusters with canonical marked: {len(valid):,}")
    print(f"Clusters without canonical (skipped): {len(clusters) - len(valid):,}")

    if not valid:
        print("Nothing to do. Mark 'y' in the canonical column and re-run.")
        return

    # Build: variant_name → (canonical_name, nrs_to_update)
    # Skip rows where the name IS the canonical (nothing to change for those)
    to_update: dict[str, tuple] = {}  # name → (canonical_name, [nrs])
    for cid, cluster in valid.items():
        canonical_name = cluster["canonical"]
        for name, nrs in cluster["variants"].items():
            if name != canonical_name:
                to_update[name] = (canonical_name, nrs)

    print(f"Name variants to normalise: {len(to_update):,}")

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

    # nr → (sheet_row, first_name, last_name)
    nr_to_row: dict[str, tuple] = {}
    # full_name → Counter of (first_name, last_name) splits (from rows with first_name filled)
    fullname_splits: dict[str, Counter] = defaultdict(Counter)

    for i, row in enumerate(rows):
        nr         = row[nr_idx].strip()
        first_name = row[first_name_idx].strip()
        last_name  = row[last_name_idx].strip()
        full_name  = row[full_name_idx].strip()

        if nr:
            nr_to_row[nr] = (i + 2, first_name, last_name)
        if full_name and first_name:
            fullname_splits[full_name][(first_name, last_name)] += 1

    # ── 3. Resolve canonical first_name + last_name ───────────────────────────
    canonical_names_needed = {c for c, _ in to_update.values()}
    canonical_split: dict[str, tuple] = {}  # canonical_name → (first_name, last_name)
    unresolved = []

    for canonical_name in canonical_names_needed:
        splits = fullname_splits.get(canonical_name)
        if splits:
            best_first, best_last = splits.most_common(1)[0][0]
            canonical_split[canonical_name] = (best_first, best_last)
        else:
            # No row with first_name found — apply as last_name only
            canonical_split[canonical_name] = ("", canonical_name)
            unresolved.append(canonical_name)

    if unresolved:
        print(f"\nCanonicals applied with last_name only ({len(unresolved):,}) — no first_name found:")
        for name in unresolved:
            print(f"  '{name}'")

    # ── 4. Build updates ──────────────────────────────────────────────────────
    updates = []       # (sheet_row, nr, new_first, new_last, old_first, old_last)
    not_found = 0
    already_correct = 0

    for name, (canonical_name, nrs) in to_update.items():
        new_first, new_last = canonical_split[canonical_name]
        for nr in nrs:
            if nr not in nr_to_row:
                not_found += 1
                continue
            sheet_row, old_first, old_last = nr_to_row[nr]
            if old_first == new_first and old_last == new_last:
                already_correct += 1
                continue
            updates.append((sheet_row, nr, new_first, new_last, old_first, old_last))

    print(f"\nRows to update:        {len(updates):,}")
    print(f"Rows already correct:  {already_correct:,}")
    if not_found:
        print(f"nrs not found in sheet: {not_found:,}")

    if updates:
        print("\nSample (up to 20):")
        for sheet_row, nr, nf, nl, of, ol in updates[:20]:
            print(f"  nr={nr}  ({of} | {ol})  →  ({nf} | {nl})")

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

    for sheet_row, _, new_first, new_last, _, _ in updates:
        if new_first:
            cell_updates.append(gspread.Cell(row=sheet_row, col=first_name_idx + 1, value=new_first))
        cell_updates.append(gspread.Cell(row=sheet_row, col=last_name_idx + 1, value=new_last))

        col_idxs = [first_name_idx, last_name_idx] if new_first else [last_name_idx]
        for col_idx in col_idxs:
            format_requests.append({
                "repeatCell": {
                    "range": {
                        "sheetId":          ws.id,
                        "startRowIndex":    sheet_row - 1,
                        "endRowIndex":      sheet_row,
                        "startColumnIndex": col_idx,
                        "endColumnIndex":   col_idx + 1,
                    },
                    "cell": {"userEnteredFormat": {"backgroundColor": YELLOW}},
                    "fields": "userEnteredFormat.backgroundColor",
                }
            })

    CHUNK_SIZE = 500
    for i in range(0, len(cell_updates), CHUNK_SIZE):
        ws.update_cells(cell_updates[i : i + CHUNK_SIZE], value_input_option="RAW")
        print(f"  Values written: {min(i + CHUNK_SIZE, len(cell_updates)):,} / {len(cell_updates):,}")

    REQ_CHUNK = 1000
    print("Applying yellow background...")
    for i in range(0, len(format_requests), REQ_CHUNK):
        ws.spreadsheet.batch_update({"requests": format_requests[i : i + REQ_CHUNK]})
        print(f"  Formatting: {min(i + REQ_CHUNK, len(format_requests)):,} / {len(format_requests):,}")

    print("\nDone.")


if __name__ == "__main__":
    main()
