"""
list_long_titles_multi_author.py

Finds titles with more than MIN_TOKENS words that appear with multiple different
authors. Fuzzy-clusters similar title variants together.

Output CSV — one row per author per cluster:
  cluster_id     : integer grouping (same for all rows in a cluster)
  title_variants : all title variants in this cluster (pipe-separated)
  author_variants: all distinct authors in this cluster (pipe-separated, most occurrences first)
  author         : one distinct author for this cluster
  occurrences    : how many rows this author appears on
  nrs            : nr values for this author (pipe-separated)
  canonical      : leave empty — fill 'y' next to the author you want to keep,
                   then run apply_canonical_author.py

Requires:
  pip install gspread rapidfuzz numpy google-auth
"""

import csv
import gspread
import numpy as np
from google.oauth2.service_account import Credentials
from rapidfuzz import fuzz, process
from collections import defaultdict

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

TITLE_COL     = "title"
FULL_NAME_COL = "full_name"
NR_COL        = "nr"
CATEGORY_COL  = "category"

SKIP_CATEGORIES = {"journal", "almanac_calendar"}

MIN_TOKENS      = 2    # title must have MORE than this many words
FUZZY_THRESHOLD = 95
OUTPUT_CSV      = "long_titles_multi_author_nrs_95_2.csv"

# ─────────────────────────────────────────────


def normalize(s: str) -> str:
    return str(s).strip().lower()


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

    for col in [TITLE_COL, FULL_NAME_COL, NR_COL, CATEGORY_COL]:
        if col not in header:
            raise ValueError(f"Column '{col}' not found. Header: {header}")

    title_idx     = header.index(TITLE_COL)
    full_name_idx = header.index(FULL_NAME_COL)
    nr_idx        = header.index(NR_COL)
    category_idx  = header.index(CATEGORY_COL)

    print(f"Found {len(rows):,} data rows.")

    # ── Collect: norm_title → {author → [nrs]} ───────────────────────────────
    norm_to_original: dict[str, str] = {}
    title_author_nrs: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        title     = row[title_idx].strip()
        full_name = row[full_name_idx].strip()
        nr        = row[nr_idx].strip()
        category  = row[category_idx].strip()

        if category in SKIP_CATEGORIES:
            continue
        if not title or not full_name:
            continue
        if len(title.split()) <= MIN_TOKENS:
            continue

        norm = normalize(title)
        norm_to_original.setdefault(norm, title)
        title_author_nrs[norm][full_name].append(nr)

    unique_norms = list(title_author_nrs.keys())
    print(f"Unique long titles (>{MIN_TOKENS} words) with authors: {len(unique_norms):,}")

    if not unique_norms:
        print("Nothing to report.")
        return

    # ── Fuzzy cluster ─────────────────────────────────────────────────────────
    print(f"Clustering titles (threshold={FUZZY_THRESHOLD})...")
    matrix = process.cdist(
        unique_norms, unique_norms,
        scorer=fuzz.ratio,
        score_cutoff=FUZZY_THRESHOLD,
    )
    np.fill_diagonal(matrix, 0)

    i_idx, j_idx = np.where(matrix > 0)
    edges    = [(unique_norms[i], unique_norms[j]) for i, j in zip(i_idx, j_idx) if i < j]
    clusters = connected_components(unique_norms, edges)

    # ── Build output rows ─────────────────────────────────────────────────────
    output_rows = []

    for cluster_id, cluster in enumerate(
        sorted(clusters, key=lambda c: -sum(
            len(title_author_nrs[n]) for n in c
        )),
        start=1,
    ):
        # Merge all authors across all title variants in this cluster
        combined: dict[str, list] = defaultdict(list)
        for norm in cluster:
            for author, nrs in title_author_nrs[norm].items():
                combined[author].extend(nrs)

        if len(combined) <= 1:
            continue  # only one author in cluster, nothing to decide

        title_variants  = " | ".join(sorted({norm_to_original[n] for n in cluster}))
        author_variants = " | ".join(
            a for a, _ in sorted(combined.items(), key=lambda x: -len(x[1]))
        )

        for author, nrs in sorted(combined.items(), key=lambda x: -len(x[1])):
            output_rows.append({
                "cluster_id":      cluster_id,
                "title_variants":  title_variants,
                "author_variants": author_variants,
                "author":          author,
                "occurrences":     len(nrs),
                "nrs":             " | ".join(nrs),
                "canonical":       "",
            })

    n_clusters = len({r["cluster_id"] for r in output_rows})
    print(f"Clusters with multiple authors: {n_clusters:,}")

    if not output_rows:
        print("Nothing to report.")
        return

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "cluster_id", "title_variants", "author_variants", "author",
            "occurrences", "nrs", "canonical",
        ], delimiter=";")
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Written {len(output_rows):,} rows ({n_clusters:,} clusters) to '{OUTPUT_CSV}'.")
    print(f"\nNext: open the CSV, add 'y' in the 'canonical' column next to")
    print(f"the author you want to keep for each cluster, then run apply_canonical_author.py")


if __name__ == "__main__":
    main()
