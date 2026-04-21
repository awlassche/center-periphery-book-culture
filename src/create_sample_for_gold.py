# %% Config & imports
import gspread
import pandas as pd
from google.oauth2.service_account import Credentials

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SOURCE_SHEET     = "books_only_with_split_author_names"
OUTPUT_SHEET     = "gold_sample"

SAMPLES = {
    "book":             1000,
    "almanac_calendar":  100,
}
RANDOM_SEED = 42

# %% Load sheet
scopes = ["https://www.googleapis.com/auth/spreadsheets"]
creds  = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
gc     = gspread.authorize(creds)

sh  = gc.open_by_key(SPREADSHEET_ID)
ws  = sh.worksheet(SOURCE_SHEET)
raw = ws.get_all_values()

df = pd.DataFrame(raw[1:], columns=raw[0])
df = df.apply(lambda col: col.str.strip() if col.dtype == object else col)
df.replace("", pd.NA, inplace=True)

print(f"Loaded {len(df):,} rows.")

# %% Sample per category
parts = []
for category, n in SAMPLES.items():
    unique = (
        df[(df["category"] == category) & df["clean_title"].notna()]
        .drop_duplicates(subset="clean_title")
    )
    s = unique.sample(n, random_state=RANDOM_SEED)
    print(f"  {category}: {len(unique):,} unique titles → sampled {len(s):,}")
    parts.append(s)

sample = pd.concat(parts).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
print(f"Total sample: {len(sample):,} rows")

# %% Write sample to a new tab
existing_sheets = [w.title for w in sh.worksheets()]
if OUTPUT_SHEET in existing_sheets:
    print(f"Sheet '{OUTPUT_SHEET}' already exists — clearing it.")
    out_ws = sh.worksheet(OUTPUT_SHEET)
    out_ws.clear()
else:
    print(f"Creating new sheet '{OUTPUT_SHEET}'.")
    out_ws = sh.add_worksheet(title=OUTPUT_SHEET, rows=len(sample) + 10, cols=len(sample.columns))

data = [sample.columns.tolist()] + sample.fillna("").values.tolist()
out_ws.update(data, value_input_option="RAW")

print(f"\nDone. Written {len(sample):,} rows to tab '{OUTPUT_SHEET}'.")

# %%
