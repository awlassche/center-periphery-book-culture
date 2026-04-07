"""
match_abbreviated_authors.py

Finds authors where an abbreviated first name (initials) matches a full first name
with the same last name. Examples:
  - "H.C. Andersen" ↔ "Hans Christian Andersen"  (H, C == Hans, Christian)
  - "A. Møller"     ↔ "Anders Møller"             (A == Anders)

Rules:
  - Last name must match exactly (case-insensitive)
  - The first letter of each token in the abbreviated first name must exactly
    match the first letter of each corresponding token in the full first name
  - At least one of the two first names must be abbreviated (contain an initial:
    a single letter, optionally followed by a dot)

Excludes categories 'journal' and 'almanac_calendar'.

Output CSV — one row per name variant per cluster:
  cluster_id : integer grouping
  name       : full_name as it appears in the sheet
  first_name : the first_name for this variant
  count      : total rows this name appears in
  titles     : all titles this name appears on (pipe-separated)
  nrs        : nr values of all rows (pipe-separated)
  canonical  : leave empty — fill 'y' next to the name you want to keep

Requires:
  pip install gspread google-auth
"""

import csv
import re
import gspread
from google.oauth2.service_account import Credentials
from collections import defaultdict, Counter

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

TITLE_COL      = "title"
FIRST_NAME_COL = "first_name"
LAST_NAME_COL  = "last_name"
FULL_NAME_COL  = "full_name"
CATEGORY_COL   = "category"
NR_COL         = "nr"

SKIP_CATEGORIES = {"journal", "almanac_calendar"}

OUTPUT_CSV = "abbreviated_author_matches_3.csv"

# ─────────────────────────────────────────────


def get_initials(first_name: str) -> tuple:
    """First letter of each whitespace/dot-separated token, uppercased."""
    tokens = re.split(r'[\s.]+', first_name.strip())
    return tuple(t[0].upper() for t in tokens if t)


def is_abbreviated(first_name: str) -> bool:
    """True if any token is a single letter (i.e. an initial, optionally with dot)."""
    tokens = re.split(r'[\s.]+', first_name.strip())
    return any(len(t) == 1 for t in tokens if t)


def connected_components(nodes: list, edges: list) -> list[set]:
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    groups: dict = defaultdict(set)
    for n in nodes:
        groups[find(n)].add(n)
    return list(groups.values())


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

    for col in [TITLE_COL, FIRST_NAME_COL, LAST_NAME_COL, FULL_NAME_COL, CATEGORY_COL, NR_COL]:
        if col not in header:
            raise ValueError(f"Column '{col}' not found. Header: {header}")

    title_idx      = header.index(TITLE_COL)
    first_name_idx = header.index(FIRST_NAME_COL)
    last_name_idx  = header.index(LAST_NAME_COL)
    full_name_idx  = header.index(FULL_NAME_COL)
    category_idx   = header.index(CATEGORY_COL)
    nr_idx         = header.index(NR_COL)

    print(f"Found {len(rows):,} data rows.")

    # ── Collect per full_name ─────────────────────────────────────────────────
    name_counts:    Counter              = Counter()
    name_titles:    dict[str, set]       = defaultdict(set)
    name_nrs:       dict[str, list]      = defaultdict(list)
    # full_name → most common (first_name, last_name) split
    name_splits:    dict[str, Counter]   = defaultdict(Counter)

    for row in rows:
        category   = row[category_idx].strip()
        title      = row[title_idx].strip()
        full_name  = row[full_name_idx].strip()
        first_name = row[first_name_idx].strip()
        last_name  = row[last_name_idx].strip()
        nr         = row[nr_idx].strip()

        if category in SKIP_CATEGORIES:
            continue
        if not full_name or not first_name or not last_name:
            continue

        name_counts[full_name] += 1
        if title:
            name_titles[full_name].add(title)
        if nr:
            name_nrs[full_name].append(nr)
        name_splits[full_name][(first_name, last_name)] += 1

    # Resolve most common split per full_name
    name_first: dict[str, str] = {}
    name_last:  dict[str, str] = {}
    for full_name, split_counter in name_splits.items():
        (first_name, last_name), _ = split_counter.most_common(1)[0]
        name_first[full_name] = first_name
        name_last[full_name]  = last_name

    all_names = list(name_counts.keys())
    print(f"Unique authors with first + last name (excl. skipped categories): {len(all_names):,}")

    # ── Group by normalised last_name, find matching pairs ───────────────────
    lastname_to_names: dict[str, list] = defaultdict(list)
    for full_name in all_names:
        lastname_to_names[name_last[full_name].lower()].append(full_name)

    edges = []
    for last_norm, group in lastname_to_names.items():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            fn_i = name_first[group[i]]
            init_i = get_initials(fn_i)
            abbr_i = is_abbreviated(fn_i)
            for j in range(i + 1, len(group)):
                fn_j = name_first[group[j]]
                if fn_i.lower() == fn_j.lower():
                    continue  # identical first names, nothing to decide
                init_j = get_initials(fn_j)
                abbr_j = is_abbreviated(fn_j)
                # At least one must be abbreviated, and initials must match exactly
                if (abbr_i or abbr_j) and init_i == init_j:
                    edges.append((group[i], group[j]))

    print(f"Matching pairs found: {len(edges):,}")

    clusters = connected_components(all_names, edges)
    multi    = [c for c in clusters if len(c) > 1]
    # Sort by total occurrences descending
    multi.sort(key=lambda c: -sum(name_counts[n] for n in c))

    print(f"Clusters: {len(multi):,}")

    if not multi:
        print("No matches found.")
        return

    # ── Write CSV ─────────────────────────────────────────────────────────────
    output_rows = []
    for cluster_id, cluster in enumerate(multi, start=1):
        sorted_names = sorted(cluster, key=lambda n: -name_counts[n])
        for name in sorted_names:
            output_rows.append({
                "cluster_id": cluster_id,
                "name":       name,
                "first_name": name_first[name],
                "count":      name_counts[name],
                "titles":     " | ".join(sorted(name_titles[name])),
                "nrs":        " | ".join(name_nrs[name]),
                "canonical":  "",
            })

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "cluster_id", "name", "first_name", "count", "titles", "nrs", "canonical",
        ], delimiter=";")
        writer.writeheader()
        writer.writerows(output_rows)

    n_clusters = len({r["cluster_id"] for r in output_rows})
    print(f"Written {len(output_rows):,} variants across {n_clusters:,} clusters to '{OUTPUT_CSV}'.")
    print(f"\nNext: open the CSV, add 'y' in the 'canonical' column next to")
    print(f"the name you want to keep for each cluster, then run normalize_author_names.py")


if __name__ == "__main__":
    main()
