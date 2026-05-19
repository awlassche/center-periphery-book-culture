"""
One-time script to download all training sheets from Google Sheets to local CSVs.
Run this once with your credentials; the resulting CSVs are used by train_category_classifier.py.

Usage:
    python download_sheets.py
"""

import os
import pandas as pd
import gspread
from google.oauth2.service_account import Credentials

CREDENTIALS_FILE  = "../../credentials.json"
SPREADSHEET_ID    = "1igymklPp-oZaOSsBC8Dog7P5xTsqYkgGL0Z3GK0bx2U"
OUTPUT_DIR        = "../data/training"

SHEETS = [
    "without_duplicates",
    "theatre_music_poems",
    "extra_gold",
    "random_sample_confidence_check",
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

scopes = ["https://www.googleapis.com/auth/spreadsheets"]
creds  = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
gc     = gspread.authorize(creds)
sh     = gc.open_by_key(SPREADSHEET_ID)

for sheet_name in SHEETS:
    print(f"Downloading '{sheet_name}'...")
    ws  = sh.worksheet(sheet_name)
    raw = ws.get_all_values()

    seen = {}
    cols = []
    for c in raw[0]:
        if c in seen:
            seen[c] += 1
            cols.append(f"{c}.{seen[c]}")
        else:
            seen[c] = 0
            cols.append(c)

    df = pd.DataFrame(raw[1:], columns=cols)
    df = df.apply(lambda col: col.str.strip() if col.dtype == object else col)
    df.replace("", None, inplace=True)

    out_path = os.path.join(OUTPUT_DIR, f"{sheet_name}.csv")
    df.to_csv(out_path, index=False)
    print(f"  Saved {len(df):,} rows → {out_path}")

print("\nDone. All sheets saved to", OUTPUT_DIR)
