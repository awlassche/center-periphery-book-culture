"""
normalize_titles.py

For each author (full_name), assigns a clean_title to rows that don't have one yet.

Algorithm per author:
  1. Match unclustered titles against already-existing clean_titles for that author
     (so re-runs at lower thresholds build on previous results)
  2. Cluster remaining unclustered titles among themselves
  3. Canonical = most frequent variant in the cluster
  4. Rows with no match found are left empty (try again with a lower threshold)

Run repeatedly with decreasing FUZZY_THRESHOLD to gradually cover more titles.

Excludes categories 'journal' and 'almanac_calendar'.

Requires:
  pip install gspread rapidfuzz numpy google-auth
"""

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

TITLE_COL       = "title"
FULL_NAME_COL   = "full_name"
CLEAN_TITLE_COL = "clean_title"
CATEGORY_COL    = "category"
NR_COL          = "nr"

SKIP_CATEGORIES = {"journal", "almanac_calendar"}

FUZZY_THRESHOLD = 80   # lower this on each re-run to catch more variants
MERGE_THRESHOLD = 86   # used in Step 3 when merging existing clean_titles;
                       # must be high enough to avoid false positives between
                       # structurally similar but semantically different titles
                       # (e.g. "Napoleons Felttog i Ægypten" vs "... i Rusland" ≈ 73%)

DRY_RUN = False

# ─────────────────────────────────────────────


def normalize(s: str) -> str:
    return str(s).strip().lower()


def cap(s: str) -> str:
    """Capitalise only the first character, leave the rest unchanged."""
    s = s.strip()
    return s[:1].upper() + s[1:] if s else s


MAX_TOKENS = 8  # long titles are compared using only their first N tokens

import re
# Matches "for aaret 1833", "for 1809", "für 1821", "f. 1845", bare year at end
_YEAR_REF_RE = re.compile(
    r'(?:\s*,?\s*\b(?:for|für|fur|f\.)\b.*\b\d{4}\b.*|\s+\d{4}[-–\d\s]*)$',
    re.IGNORECASE
)
# Matches "Nr. 1", "No. 3", "Num. 12", etc. to end of string
_NR_REF_RE = re.compile(
    r'\s*,?\s*\b(?:nr|no|num)\.?\s+\d+.*$',
    re.IGNORECASE
)

STRIP_SERIAL_CATEGORIES = {"almanac_calendar", "journal"}

def strip_serial_ref(title: str) -> str:
    """Remove year and issue-number references from serial/almanac titles."""
    cleaned = _YEAR_REF_RE.sub('', title)
    cleaned = _NR_REF_RE.sub('', cleaned)
    cleaned = cleaned.strip().rstrip(',').strip()
    return cap(cleaned) if cleaned else title

def comparison_norm(norm: str) -> str:
    """For long titles, truncate to first MAX_TOKENS tokens for comparison."""
    tokens = norm.split()
    return " ".join(tokens[:MAX_TOKENS]) if len(tokens) > MAX_TOKENS else norm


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

    for col in [TITLE_COL, FULL_NAME_COL, CLEAN_TITLE_COL, CATEGORY_COL, NR_COL]:
        if col not in header:
            raise ValueError(f"Column '{col}' not found. Header: {header}")

    title_idx       = header.index(TITLE_COL)
    full_name_idx   = header.index(FULL_NAME_COL)
    clean_title_idx = header.index(CLEAN_TITLE_COL)
    category_idx    = header.index(CATEGORY_COL)
    nr_idx          = header.index(NR_COL)

    print(f"Found {len(rows):,} data rows.")

    # ── Collect per author ────────────────────────────────────────────────────
    # author → norm_title → {"original": str, "nrs": [str]}
    author_unclustered: dict[str, dict[str, dict]] = defaultdict(dict)
    # author → clean_title → [nrs] (already assigned rows)
    author_clean_nrs: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    # nr → sheet_row
    nr_to_row: dict[str, int] = {}
    # nr → original title (for sample output)
    nr_to_title: dict[str, str] = {}
    # nr → category
    nr_to_category: dict[str, str] = {}
    # nr → clean_title to write (initialised here so collection loop can populate it too)
    assignments: dict[str, str] = {}

    for i, row in enumerate(rows):
        category    = row[category_idx].strip()
        title       = row[title_idx].strip()
        full_name   = row[full_name_idx].strip()
        clean_title = row[clean_title_idx].strip()
        nr          = row[nr_idx].strip()

        if nr:
            nr_to_row[nr] = i + 2
            if title:
                nr_to_title[nr] = title
            if category:
                nr_to_category[nr] = category

        if category in SKIP_CATEGORIES or not title:
            continue

        author_key = full_name if full_name else "__no_author__"

        if clean_title:
            if category in STRIP_SERIAL_CATEGORIES:
                stripped = strip_serial_ref(clean_title)
                if stripped != clean_title and nr:
                    assignments[nr] = stripped  # write corrected version back
                clean_title = stripped if stripped else clean_title
            if nr:
                author_clean_nrs[author_key][clean_title].append(nr)
        else:
            norm = normalize(title)
            if norm not in author_unclustered[author_key]:
                author_unclustered[author_key][norm] = {"original": title, "nrs": []}
            if nr:
                author_unclustered[author_key][norm]["nrs"].append(nr)

    total_unclustered = sum(
        len(entry["nrs"])
        for nm in author_unclustered.values()
        for entry in nm.values()
    )
    print(f"Authors with unclustered rows: {len(author_unclustered):,}")
    print(f"Total unclustered rows:        {total_unclustered:,}")

    # ── Process per author ────────────────────────────────────────────────────
    # nr → clean_title to write
    assignments: dict[str, str] = {}

    matched_to_existing = 0
    matched_to_new      = 0
    left_empty          = 0

    for full_name, norm_map in author_unclustered.items():
        norms = list(norm_map.keys())

        # Step 1: match unclustered titles against existing clean_titles
        existing_cleans = list(author_clean_nrs[full_name].keys())
        remaining_norms = []

        norm_existing_cleans = [normalize(c) for c in existing_cleans]

        for norm in norms:
            entry = norm_map[norm]
            matched = False
            if existing_cleans:
                # Try truncated form first, then fall back to full norm
                for query in dict.fromkeys([comparison_norm(norm), norm]):
                    match = process.extractOne(
                        query,
                        norm_existing_cleans,
                        scorer=fuzz.ratio,
                        score_cutoff=FUZZY_THRESHOLD,
                    )
                    if match:
                        clean = existing_cleans[match[2]]
                        for nr in entry["nrs"]:
                            assignments[nr] = cap(clean)
                        matched_to_existing += len(entry["nrs"])
                        matched = True
                        break
            if not matched:
                remaining_norms.append(norm)

        if not remaining_norms:
            continue

        # Step 2: cluster remaining unclustered titles among themselves
        if len(remaining_norms) == 1:
            entry = norm_map[remaining_norms[0]]
            if len(entry["nrs"]) > 1:
                # Same title repeated — no spelling variation, keep as-is
                for nr in entry["nrs"]:
                    assignments[nr] = cap(entry["original"])
                matched_to_new += len(entry["nrs"])
            else:
                left_empty += len(entry["nrs"])
            continue

        comp_norms = [comparison_norm(n) for n in remaining_norms]
        matrix = process.cdist(
            comp_norms, comp_norms,
            scorer=fuzz.ratio,
            score_cutoff=FUZZY_THRESHOLD,
        )
        np.fill_diagonal(matrix, 0)
        i_idx, j_idx = np.where(matrix > 0)
        edges = [(remaining_norms[i], remaining_norms[j])
                 for i, j in zip(i_idx, j_idx) if i < j]
        clusters = connected_components(remaining_norms, edges)

        for cluster in clusters:
            if len(cluster) == 1:
                entry = norm_map[list(cluster)[0]]
                if len(entry["nrs"]) > 1:
                    # Same title repeated — no spelling variation, keep as-is
                    for nr in entry["nrs"]:
                        assignments[nr] = cap(entry["original"])
                    matched_to_new += len(entry["nrs"])
                else:
                    left_empty += len(entry["nrs"])
                continue

            # Canonical = most frequent variant
            canonical_norm = max(cluster, key=lambda n: len(norm_map[n]["nrs"]))
            canonical_title = cap(norm_map[canonical_norm]["original"])

            for norm in cluster:
                for nr in norm_map[norm]["nrs"]:
                    assignments[nr] = canonical_title
                matched_to_new += len(norm_map[norm]["nrs"])

    # ── Step 3: merge existing clean_titles that now fall within threshold ──────
    # For each author, fuzzy-cluster their already-assigned clean_title values.
    # If two clean_titles are now close enough, keep the most frequent one and
    # remap all rows carrying the losing clean_title.
    merged_clean_titles = 0

    all_authors_with_cleans = set(author_clean_nrs.keys())
    for full_name in all_authors_with_cleans:
        clean_nrs_map = dict(author_clean_nrs[full_name])  # clean_title → [nrs]

        cleans = list(clean_nrs_map.keys())
        if len(cleans) < 2:
            continue

        comp_cleans = [comparison_norm(normalize(c)) for c in cleans]
        matrix = process.cdist(
            comp_cleans, comp_cleans,
            scorer=fuzz.ratio,
            score_cutoff=MERGE_THRESHOLD,
        )
        np.fill_diagonal(matrix, 0)
        i_idx, j_idx = np.where(matrix > 0)
        edges = [(cleans[i], cleans[j]) for i, j in zip(i_idx, j_idx) if i < j]
        clusters = connected_components(cleans, edges)

        for cluster in clusters:
            if len(cluster) == 1:
                continue
            # Winner = most frequent (most nrs); ties broken by shortest title
            winner = max(cluster, key=lambda c: (len(clean_nrs_map[c]), -len(c)))
            for loser in cluster:
                if loser == winner:
                    continue
                for nr in clean_nrs_map[loser]:
                    assignments[nr] = cap(winner)
                    merged_clean_titles += 1

    print(f"\nAssignments from existing clean_titles: {matched_to_existing:,}")
    print(f"Assignments from new clusters:          {matched_to_new:,}")
    print(f"Merged existing clean_titles:           {merged_clean_titles:,}")
    print(f"Left empty (no match at threshold {FUZZY_THRESHOLD}): {left_empty:,}")
    print(f"Total rows to write:                    {len(assignments):,}")

    if not assignments:
        print("Nothing to write.")
        return

    # ── Strip year/number references from serial clean_titles ────────────────
    serial_stripped = 0
    for nr in list(assignments):
        if nr_to_category.get(nr) in STRIP_SERIAL_CATEGORIES:
            stripped = strip_serial_ref(assignments[nr])
            if stripped != assignments[nr]:
                assignments[nr] = stripped
                serial_stripped += 1

    if serial_stripped:
        print(f"Serial year/number references stripped: {serial_stripped:,}")

    # ── Random sample ─────────────────────────────────────────────────────────
    import random
    sample = random.sample(list(assignments.items()), min(50, len(assignments)))
    print("\nRandom sample of 50 assignments (original title → clean_title):")
    for nr, clean in sorted(sample, key=lambda x: nr_to_title.get(x[0], "")):
        original = nr_to_title.get(nr, "?")
        changed  = "  *" if original != clean else ""
        print(f"  nr={nr:<10}  {original!r:50s}  →  {clean!r}{changed}")

    if DRY_RUN:
        print(f"\n[DRY RUN] Would write clean_title to {len(assignments):,} rows.")
        print("Set DRY_RUN = False to apply.")
        return

    # ── Write ─────────────────────────────────────────────────────────────────
    print(f"\nWriting {len(assignments):,} rows...")

    cell_updates = []
    for nr, clean_title in assignments.items():
        if nr not in nr_to_row:
            continue
        sheet_row = nr_to_row[nr]
        cell_updates.append(
            gspread.Cell(row=sheet_row, col=clean_title_idx + 1, value=clean_title)
        )

    CHUNK_SIZE = 500
    for i in range(0, len(cell_updates), CHUNK_SIZE):
        ws.update_cells(cell_updates[i : i + CHUNK_SIZE], value_input_option="RAW")
        print(f"  Written: {min(i + CHUNK_SIZE, len(cell_updates)):,} / {len(cell_updates):,}")

    print("\nDone.")


if __name__ == "__main__":
    main()
