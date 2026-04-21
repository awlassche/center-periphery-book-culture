# %% Imports & config
import gspread
import pandas as pd
from google.oauth2.service_account import Credentials

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

# %% Load sheet
scopes = ["https://www.googleapis.com/auth/spreadsheets"]
creds  = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
gc     = gspread.authorize(creds)

ws  = gc.open_by_key(SPREADSHEET_ID).worksheet(SHEET_NAME)
raw = ws.get_all_values()

df = pd.DataFrame(raw[1:], columns=raw[0])
df = df.apply(lambda col: col.str.strip() if col.dtype == object else col)
df.replace("", pd.NA, inplace=True)

print(f"Loaded {len(df):,} rows × {len(df.columns)} columns.")
print(f"Columns: {list(df.columns)}")

# %% Rows per category
df["category"].value_counts(dropna=False)

# %% Check column distribution
df["check"].value_counts(dropna=False)

# %% clean_title coverage
has_clean = df["clean_title"].notna()
pd.Series({
    "with clean_title":    has_clean.sum(),
    "without clean_title": (~has_clean).sum(),
})

# %% clean_title coverage per category
ct = df.groupby("category", dropna=False)["clean_title"].agg(
    filled="count",
    total="size",
)
ct["missing"]    = ct["total"] - ct["filled"]
ct["pct_filled"] = (ct["filled"] / ct["total"] * 100).round(1)
ct.sort_values("total", ascending=False)

# %% Top 20 authors by row count
df["full_name"].value_counts(dropna=True).head(20)

# %% Top 20 authors by distinct clean_titles
(
    df[df["clean_title"].notna()]
    .groupby("full_name")["clean_title"]
    .nunique()
    .sort_values(ascending=False)
    .head(20)
)

# %% Top 20 clean_titles per category
for category, group in df.groupby("category", dropna=False):
    top = group["clean_title"].value_counts(dropna=True).head(20)
    if top.empty:
        continue
    print(f"\n-- {category} ({len(group):,} rows) --")
    print(top.to_string())

# %% Rows without any author info
no_author = df["full_name"].isna()
print(f"{no_author.sum():,} rows have no full_name")

# %%
books = df[df["category"] == "book"]

print(books["clean_title"].isna().sum())
print(books["clean_title"].value_counts(dropna=False).head(20))
print(books['clean_title'].nunique(dropna=True))

# %%
