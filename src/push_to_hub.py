"""
Push the Google Sheets dataset 'books_only_with_split_author_names' to Hugging Face Hub.

Usage:
    python push_to_hub.py --repo_id your-username/danish-book-ads [--private]
"""

import argparse
import gspread
import pandas as pd
from google.oauth2.service_account import Credentials
from datasets import Dataset

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"


def load_sheet() -> pd.DataFrame:
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    creds  = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
    gc     = gspread.authorize(creds)
    ws     = gc.open_by_key(SPREADSHEET_ID).worksheet(SHEET_NAME)
    raw    = ws.get_all_values()
    df     = pd.DataFrame(raw[1:], columns=raw[0])
    df     = df.apply(lambda col: col.str.strip() if col.dtype == object else col)
    df.replace("", None, inplace=True)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_id", type=str, required=True,
                        help="HuggingFace dataset repo ID, e.g. 'username/dataset-name'")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    print(f"Loading sheet '{SHEET_NAME}' from Google Sheets...")
    df = load_sheet()
    print(f"  {len(df):,} rows × {len(df.columns)} columns")
    print(f"  Columns: {df.columns.tolist()}")

    ds = Dataset.from_pandas(df, preserve_index=False)

    print(f"\nPushing to Hub: {args.repo_id} (private={args.private})")
    ds.push_to_hub(args.repo_id, private=args.private)
    print("Done!")


if __name__ == "__main__":
    main()
