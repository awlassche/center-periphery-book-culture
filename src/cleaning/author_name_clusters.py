"""
author_name_clusters.py

Clusters author names that are BOTH:
  1. Fuzzy-similar to each other (likely spelling variants of the same name)
  2. Appearing on at least one shared title (fuzzy match)

Output CSV — one row per name variant per cluster:
  cluster_id : integer grouping
  name       : this specific variant
  count      : total number of rows this variant appears in
  titles     : all titles this variant appears on (pipe-separated)
  nrs        : nr values of all rows for this variant (pipe-separated)
  canonical  : leave empty — fill 'y' next to the name you want to keep,
               then run normalize_author_names.py

Excludes rows with category 'journal' or 'almanac_calendar'.

Requires:
  pip install gspread rapidfuzz numpy google-auth
"""

import csv
import gspread
import numpy as np
from google.oauth2.service_account import Credentials
from rapidfuzz import fuzz, process
from collections import defaultdict, Counter

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

TITLE_COL     = "title"
FULL_NAME_COL = "full_name"
CATEGORY_COL  = "category"
NR_COL        = "nr"

SKIP_CATEGORIES = {"journal", "almanac_calendar"}

# Pairwise author name similarity threshold (uses fuzz.ratio = plain edit distance).
# WRatio is intentionally avoided: its token-based sub-scorers cause abbreviated
# names like "A. F. Just" to match anything sharing initials.
NAME_SIMILAR_THRESHOLD  = 88
TITLE_SIMILAR_THRESHOLD = 80  # titles must score at least this to count as shared

OUTPUT_CSV = "author_name_clusters_88_7.csv"

# ─────────────────────────────────────────────


def connected_components(nodes: list, edges: list[tuple]) -> list[set]:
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

    clusters: dict = defaultdict(set)
    for n in nodes:
        clusters[find(n)].add(n)
    return list(clusters.values())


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

    for col in [TITLE_COL, FULL_NAME_COL, CATEGORY_COL, NR_COL]:
        if col not in header:
            raise ValueError(f"Column '{col}' not found. Header: {header}")

    title_idx     = header.index(TITLE_COL)
    full_name_idx = header.index(FULL_NAME_COL)
    category_idx  = header.index(CATEGORY_COL)
    nr_idx        = header.index(NR_COL)

    print(f"Found {len(rows):,} data rows.")

    # ── Build lookup structures ───────────────────────────────────────────────
    name_counts: Counter = Counter()
    name_titles: dict[str, set]  = defaultdict(set)
    name_nrs:    dict[str, list] = defaultdict(list)

    for row in rows:
        category  = row[category_idx].strip()
        title     = row[title_idx].strip()
        full_name = row[full_name_idx].strip()
        nr        = row[nr_idx].strip()
        if category in SKIP_CATEGORIES:
            continue
        if title and full_name:
            name_counts[full_name] += 1
            name_titles[full_name].add(title)
            if nr:
                name_nrs[full_name].append(nr)

    all_names = list(name_counts.keys())
    print(f"Unique author names (excl. skipped categories): {len(all_names):,}")

    # ── Cluster names ─────────────────────────────────────────────────────────
    print(f"Clustering (threshold={NAME_SIMILAR_THRESHOLD})...")

    matrix = process.cdist(
        all_names, all_names,
        scorer=fuzz.ratio,
        score_cutoff=NAME_SIMILAR_THRESHOLD,
    )
    np.fill_diagonal(matrix, 0)

    i_idx, j_idx = np.where(matrix > 0)
    edges = [(all_names[i], all_names[j]) for i, j in zip(i_idx, j_idx) if i < j]
    print(f"Similar name pairs found: {len(edges):,}")

    clusters = connected_components(all_names, edges)
    variant_clusters = [c for c in clusters if len(c) > 1]
    variant_clusters.sort(key=len, reverse=True)

    print(f"Clusters with name variants (before title filter): {len(variant_clusters):,}")

    # ── Filter: keep only clusters where names share at least one fuzzy title ─
    def shared_titles_for_pair(names_a: set, names_b: set) -> set:
        """Return titles from names_a that fuzzy-match any title from names_b."""
        titles_a = list(names_a)
        titles_b = list(names_b)
        shared = set()
        for ta in titles_a:
            match = process.extractOne(
                ta, titles_b,
                scorer=fuzz.ratio,
                score_cutoff=TITLE_SIMILAR_THRESHOLD,
            )
            if match:
                shared.add(ta)
        return shared

    filtered_clusters = []
    for cluster in variant_clusters:
        names = list(cluster)
        name_shared: dict[str, set] = {n: set() for n in names}
        has_shared = False
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                shared = shared_titles_for_pair(
                    name_titles[names[i]], name_titles[names[j]]
                )
                if shared:
                    has_shared = True
                    name_shared[names[i]] |= shared
                    name_shared[names[j]] |= shared_titles_for_pair(
                        name_titles[names[j]], name_titles[names[i]]
                    )
        if has_shared:
            filtered_clusters.append((cluster, name_shared))

    # Sort clusters by total occurrences descending
    filtered_clusters.sort(
        key=lambda x: -sum(name_counts[n] for n in x[0])
    )

    print(f"Clusters after shared-title filter: {len(filtered_clusters):,}")

    # ── Write CSV ─────────────────────────────────────────────────────────────
    print(f"\nWriting report to '{OUTPUT_CSV}'...")

    output_rows = []
    for cluster_id, (cluster, name_shared) in enumerate(filtered_clusters, start=1):
        # Sort variants by occurrences descending
        sorted_names = sorted(cluster, key=lambda n: -name_counts[n])

        for name in sorted_names:
            if not name_shared[name]:
                continue
            output_rows.append({
                "cluster_id": cluster_id,
                "name":       name,
                "count":      name_counts[name],
                "titles":     " | ".join(sorted(name_titles[name])),
                "nrs":        " | ".join(name_nrs[name]),
                "canonical":  "",
            })

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "cluster_id", "name", "count", "titles", "nrs", "canonical",
        ], delimiter=";")
        writer.writeheader()
        writer.writerows(output_rows)

    n_clusters = len({r["cluster_id"] for r in output_rows})
    print(f"Written {len(output_rows):,} name variants across {n_clusters:,} clusters to '{OUTPUT_CSV}'.")
    print(f"\nNext: open the CSV, add 'y' in the 'canonical' column next to")
    print(f"the name you want to keep for each cluster, then run normalize_author_names.py")


if __name__ == "__main__":
    main()
