"""
check_multi_author_titles.py

AUTO-CHECK ambiguous titles.
Titles that appear with >= MIN_AUTHORS_AMBIGUOUS *dissimilar* authors have no
single assignable author. Rows for these titles that have no author and are not
yet checked are marked 'auto-check'.

Name variants are collapsed via the clusters produced by author_name_clusters.py
before counting distinct authors, so "H.C. Andersen" and "H. C. Andersen" count
as one.

Requires:
  pip install gspread rapidfuzz numpy google-auth
"""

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
CHECK_COL     = "check"

# A title needs at least this many distinct, dissimilar authors before
# its no-author rows are auto-checked
MIN_AUTHORS_AMBIGUOUS = 2

# Pairwise author name similarity threshold (uses fuzz.ratio = plain edit distance).
# WRatio is intentionally avoided: its token-based sub-scorers cause abbreviated
# names like "A. F. Just" to match anything sharing initials.
NAME_SIMILAR_THRESHOLD = 80

DRY_RUN = False

# ─────────────────────────────────────────────


def normalize(s: str) -> str:
    return str(s).strip().lower()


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

    for col in [TITLE_COL, FULL_NAME_COL, CHECK_COL]:
        if col not in header:
            raise ValueError(f"Column '{col}' not found. Header: {header}")

    title_idx     = header.index(TITLE_COL)
    full_name_idx = header.index(FULL_NAME_COL)
    check_idx     = header.index(CHECK_COL)

    print(f"Found {len(rows):,} data rows.")

    # ── Build lookup structures ───────────────────────────────────────────────
    name_counts: Counter = Counter()
    title_authors: dict[str, set] = defaultdict(set)

    for row in rows:
        title     = row[title_idx].strip()
        full_name = row[full_name_idx].strip()
        if title and full_name:
            name_counts[full_name] += 1
            title_authors[normalize(title)].add(full_name)

    all_names = list(name_counts.keys())
    print(f"Unique author names: {len(all_names):,}")

    # ── Cluster names to collapse variants ───────────────────────────────────
    print(f"Clustering author names (threshold={NAME_SIMILAR_THRESHOLD})...")

    matrix = process.cdist(
        all_names, all_names,
        scorer=fuzz.ratio,
        score_cutoff=NAME_SIMILAR_THRESHOLD,
    )
    np.fill_diagonal(matrix, 0)

    i_idx, j_idx = np.where(matrix > 0)
    edges = [(all_names[i], all_names[j]) for i, j in zip(i_idx, j_idx) if i < j]

    clusters = connected_components(all_names, edges)

    name_to_canonical: dict[str, str] = {}
    for cluster in clusters:
        canonical = max(cluster, key=lambda n: name_counts[n])
        for name in cluster:
            name_to_canonical[name] = canonical
    for name in all_names:
        name_to_canonical.setdefault(name, name)

    # ── Find ambiguous titles ─────────────────────────────────────────────────
    ambiguous_titles = set()
    for norm_title, authors in title_authors.items():
        if len(authors) <= 1:
            continue
        canonical_authors = {name_to_canonical[a] for a in authors}
        if len(canonical_authors) >= MIN_AUTHORS_AMBIGUOUS:
            ambiguous_titles.add(norm_title)

    print(f"Ambiguous titles (≥{MIN_AUTHORS_AMBIGUOUS} distinct authors): {len(ambiguous_titles):,}")

    # ── Collect rows to mark ──────────────────────────────────────────────────
    rows_to_mark = []
    for i, row in enumerate(rows):
        title     = row[title_idx].strip()
        full_name = row[full_name_idx].strip()
        check     = row[check_idx].strip()

        if not title or full_name:
            continue
        if check in ("check", "auto-check"):
            continue
        if normalize(title) in ambiguous_titles:
            rows_to_mark.append((i + 2, title))

    print(f"Rows to auto-check (no author, not yet checked): {len(rows_to_mark):,}")

    if rows_to_mark:
        print("\nSample (up to 20):")
        for sheet_row, title in rows_to_mark[:20]:
            print(f"  Row {sheet_row:>6}: '{title}'")

    if not rows_to_mark:
        print("Nothing to write.")
        return

    if DRY_RUN:
        print(f"\n[DRY RUN] Would write 'auto-check' to {len(rows_to_mark):,} cells.")
        print("Set DRY_RUN = False to apply.")
        return

    print(f"\nWriting 'auto-check' to {len(rows_to_mark):,} cells...")

    cell_updates = [
        gspread.Cell(row=sheet_row, col=check_idx + 1, value="auto-check")
        for sheet_row, _ in rows_to_mark
    ]

    CHUNK_SIZE = 500
    for i in range(0, len(cell_updates), CHUNK_SIZE):
        ws.update_cells(cell_updates[i : i + CHUNK_SIZE], value_input_option="RAW")
        print(f"  Written {min(i + CHUNK_SIZE, len(cell_updates)):,} / {len(cell_updates):,}")

    print("\nDone.")


if __name__ == "__main__":
    main()
