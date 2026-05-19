"""
Push data/gold_predicted_book_ads.csv to Hugging Face Hub.

Usage:
    python push_gold_to_hub.py --repo_id your-username/danish-book-ads-gold [--private]
"""

import argparse
import pandas as pd
from datasets import Dataset

CSV_PATH = "../data/gold_predicted_book_ads.csv"


def parse_embedding(s):
    if pd.isna(s):
        return None
    return [float(x) for x in s.strip().strip("[]").split()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_id", type=str, required=True)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    print(f"Loading {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH, index_col=0, low_memory=False)
    print(f"  {len(df):,} rows, columns: {df.columns.tolist()}")

    print("Parsing embeddings...")
    df["pooled"] = df["pooled"].apply(parse_embedding)

    ds = Dataset.from_pandas(df, preserve_index=False)
    print(f"Pushing to Hub: {args.repo_id} (private={args.private})")
    ds.push_to_hub(args.repo_id, private=args.private)
    print("Done!")


if __name__ == "__main__":
    main()
