#!/usr/bin/env python3
"""
Extract structured book-ad metadata from Danish 19th-century newspaper announcements.

Usage:
  python extract_book_ads.py \
    --input ../data/gold_predicted_book_ads.csv \
    --output_dir ../data/extracted_books \
    --model gpt-4o-mini \
    --flush_every 200 \
    --max_rows 138000

Notes:
- Requires env var: OPENAI_API_KEY
- Saves progress incrementally and can resume.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
from tqdm import tqdm

from openai import OpenAI


# -----------------------------
# Constants
# -----------------------------
NO_BOOK_VALUE = "NO_BOOK"

OUTPUT_COLUMNS = [
    "id", "date", "text",
    "title", "author", "sender", "category", "subscription",
]

# Regex for parsing model output
PATTERN = re.compile(
    r"title:\s*(.*?)\n"
    r"author:\s*(.*?)\n"
    r"sender:\s*(.*?)\n"
    r"category:\s*(.*?)\n"
    r"subscription:\s*(.*?)(?:\n|$)",
    re.DOTALL
)


DEFAULT_SYSTEM_PROMPT = (
    "Here is an announcement in a Danish nineteenth-century newspaper. Your task is to see if there are books or journals advertised "
    "in the announcement, and if so, to extract the following information for every title: title, author, sender (who wrote or posted the "
    "announcement? often a book seller or individual, sometimes the author), category (what type of title is advertised? Choose from: book, "
    "journal, almanac, calendar, other), subscription (is it a subscription plan? Does the ad ask for subscribers? Choose from: yes, no, unclear), "
    "using always the following format:\n\n"
    "   title: <title>\n"
    "   author: <author name>\n"
    "   sender: <sender name>\n"
    "   category: <type>\n"
    "   subscription: <yes, no or unclear>\n\n"
    "Guidelines:\n"
    "1. Only extract books and journals if a clear title is mentioned. If it is only a general description of a plan to write a book, consider that as if no book or journal titles are mentioned.\n"
    "2. Carefully identify the beginning and end of each book title. Pay attention to capitalization, italics, quotation marks, or context that may indicate a book title.\n"
    "3. If the announcement mentions multiple book titles, extract each one separately.\n"
    "4. Do not include the title of an author (e.g. 'Prof. Baggesen' -> 'Baggesen'). If the author is missing or unclear, use 'NO_AUTHOR'. "
    "If the sender is missing or unclear, use 'NO_SENDER'.\n"
    "5. Do not treat product listings, theater plays, chapter titles, etc. as book titles.\n"
    "6. If multiple sale locations are given, sender is unclear -> return 'NO_SENDER'.\n"
    "7. Do not include log books / blank notebooks.\n"
    "8. If no book or journal titles are present in the announcement, return exactly this and do not add other information:\n"
    "   title: NO_BOOK\n"
    "   author: NO_BOOK\n"
    "   sender: NO_BOOK\n"
    "   category: NO_BOOK\n"
    "   subscription: NO_BOOK\n\n"
    "Use these guidelines and examples to enhance extraction accuracy and maintain the required output format.\n"
)


# -----------------------------
# Retry helpers (exponential backoff + jitter)
# Recommended by OpenAI docs for 429/rate limits. :contentReference[oaicite:2]{index=2}
# -----------------------------
def sleep_with_jitter(base_seconds: float) -> None:
    jitter = random.uniform(0, 0.25 * base_seconds)
    time.sleep(base_seconds + jitter)


def chat_with_retry(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_text: str,
    temperature: float = 0.3,
    max_tokens: int = 800,
    max_retries: int = 10,
) -> str:
    """
    Robust chat call with exponential backoff for transient failures.
    """
    delay = 1.0
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content.strip()

        except Exception as e:
            # This catches RateLimit and transient 5xx/network errors.
            # We back off and retry.
            if attempt == max_retries - 1:
                raise
            sleep_with_jitter(delay)
            delay = min(delay * 2, 60.0)

    # Unreachable
    raise RuntimeError("Retry loop exited unexpectedly.")


# -----------------------------
# Parsing + normalization
# -----------------------------
def parse_extraction(result_text: str) -> List[Dict[str, str]]:
    matches = list(PATTERN.finditer(result_text))
    if not matches:
        # If parsing fails, treat as NO_BOOK row.
        return [{
            "title": NO_BOOK_VALUE,
            "author": NO_BOOK_VALUE,
            "sender": NO_BOOK_VALUE,
            "category": NO_BOOK_VALUE,
            "subscription": NO_BOOK_VALUE,
        }]

    entries: List[Dict[str, str]] = []
    for m in matches:
        entries.append({
            "title": m.group(1).strip(),
            "author": m.group(2).strip(),
            "sender": m.group(3).strip(),
            "category": m.group(4).strip(),
            "subscription": m.group(5).strip(),
        })
    return entries


def enforce_no_book_invariant(df: pd.DataFrame) -> pd.DataFrame:
    """
    If title == NO_BOOK, force all columns to NO_BOOK.
    """
    overwrite_cols = ["author", "sender", "category", "subscription"]
    mask = df["title"] == NO_BOOK_VALUE
    df.loc[mask, overwrite_cols] = NO_BOOK_VALUE
    return df


# -----------------------------
# Core extraction for one article
# -----------------------------
def analyze_document(
    client: OpenAI,
    model: str,
    document_text: str,
    system_prompt: Optional[str] = None,
) -> pd.DataFrame:
    prompt = system_prompt or DEFAULT_SYSTEM_PROMPT

    result_text = chat_with_retry(
        client=client,
        model=model,
        system_prompt=prompt,
        user_text=document_text,
        temperature=0.3,
        max_tokens=800,
        max_retries=10,
    )

    rows = parse_extraction(result_text)
    df = pd.DataFrame(rows)

    # Standardize subscription casing a bit
    df["subscription"] = df["subscription"].astype(str).str.strip()

    return df


# -----------------------------
# Incremental output helpers
# -----------------------------
def load_processed_ids(progress_jsonl: str) -> set:
    """
    Read JSONL progress file and collect processed ids (article-level).
    We write one record per article with key "id".
    """
    if not os.path.exists(progress_jsonl):
        return set()

    processed = set()
    with open(progress_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                processed.add(str(obj["id"]))
            except Exception:
                continue
    return processed


def append_progress(progress_jsonl: str, article_id: str) -> None:
    with open(progress_jsonl, "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": article_id}, ensure_ascii=False) + "\n")


def flush_rows_to_parquet(rows: List[Dict[str, str]], out_path: str) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    # append-friendly pattern: write to parquet "part" files
    df.to_parquet(out_path, index=False)


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV with columns: id, date, text")
    parser.add_argument("--output_dir", required=True, help="Directory to write outputs")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--flush_every", type=int, default=200, help="Flush every N articles")
    parser.add_argument("--max_rows", type=int, default=None, help="Optional cap for debugging")
    parser.add_argument("--prompt_file", default=None, help="Optional file containing system prompt text")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing env var OPENAI_API_KEY")

    os.makedirs(args.output_dir, exist_ok=True)

    # Optional prompt override from file
    system_prompt = None
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            system_prompt = f.read()

    client = OpenAI(api_key=api_key)

    # Load input
    df_in = pd.read_csv(args.input, index_col=0)
    needed = {"id", "text"}
    if not needed.issubset(df_in.columns):
        raise ValueError(f"Input must contain columns at least {needed}. Found: {list(df_in.columns)}")

    if "date" not in df_in.columns:
        df_in["date"] = None

    if args.max_rows is not None:
        df_in = df_in.iloc[: args.max_rows].copy()

    df_in["id"] = df_in["id"].astype(str)

    # Resume support
    progress_jsonl = os.path.join(args.output_dir, "processed_ids.jsonl")
    processed_ids = load_processed_ids(progress_jsonl)

    # We'll write parquet parts and then merge at the end
    part_dir = os.path.join(args.output_dir, "parts")
    os.makedirs(part_dir, exist_ok=True)

    buffered_rows: List[Dict[str, str]] = []
    part_idx = 0

    # Iterate
    for _, row in tqdm(df_in.iterrows(), total=len(df_in)):
        article_id = str(row["id"])

        if article_id in processed_ids:
            continue

        raw_text = row["text"]
        date = row.get("date", None)

        try:
            df_out = analyze_document(
                client=client,
                model=args.model,
                document_text=raw_text,
                system_prompt=system_prompt,
            )

            # Attach metadata to each extracted row
            df_out["id"] = article_id
            df_out["date"] = date
            df_out["text"] = raw_text

            # Enforce NO_BOOK invariant
            df_out = enforce_no_book_invariant(df_out)

            # Normalize whitespace (optional but useful)
            for c in ["title", "author", "sender", "category", "subscription"]:
                df_out[c] = df_out[c].astype(str).str.strip()

            buffered_rows.extend(df_out[OUTPUT_COLUMNS].to_dict("records"))

            # Mark article as processed (article-level progress)
            append_progress(progress_jsonl, article_id)
            processed_ids.add(article_id)

        except Exception as e:
            # Log error and continue
            err_path = os.path.join(args.output_dir, "errors.log")
            with open(err_path, "a", encoding="utf-8") as f:
                f.write(f"{article_id}\t{repr(e)}\n")

            # Still mark as processed? Usually NO — so you can retry later.
            # If you prefer to skip permanently, uncomment:
            # append_progress(progress_jsonl, article_id)
            # processed_ids.add(article_id)
            continue

        # Periodic flush to disk
        if len(processed_ids) % args.flush_every == 0 and buffered_rows:
            part_path = os.path.join(part_dir, f"books_part_{part_idx:05d}.parquet")
            flush_rows_to_parquet(buffered_rows, part_path)
            buffered_rows = []
            part_idx += 1

    # Final flush
    if buffered_rows:
        part_path = os.path.join(part_dir, f"books_part_{part_idx:05d}.parquet")
        flush_rows_to_parquet(buffered_rows, part_path)

    # Merge parts into final datasets
    part_files = sorted(
        os.path.join(part_dir, fn) for fn in os.listdir(part_dir) if fn.endswith(".parquet")
    )
    if not part_files:
        print("No outputs written (maybe everything was already processed).")
        return

    books_df = pd.concat([pd.read_parquet(p) for p in part_files], ignore_index=True)

    # Save full (including NO_BOOK rows)
    full_parquet = os.path.join(args.output_dir, "books_full.parquet")
    full_csv = os.path.join(args.output_dir, "books_full.csv")
    books_df.to_parquet(full_parquet, index=False)
    books_df.to_csv(full_csv, index=False)

    # Save only real books
    only_books = books_df[books_df["title"] != NO_BOOK_VALUE].copy()
    only_parquet = os.path.join(args.output_dir, "books_only.parquet")
    only_csv = os.path.join(args.output_dir, "books_only.csv")
    only_books.to_parquet(only_parquet, index=False)
    only_books.to_csv(only_csv, index=False)

    print(f"Saved:\n- {full_parquet}\n- {only_parquet}")
    print(f"Extracted rows total: {len(books_df)}")
    print(f"NO_BOOK rows: {int((books_df['title'] == NO_BOOK_VALUE).sum())}")
    print(f"Only-book rows: {len(only_books)}")

    # Optional: save as Hugging Face dataset
    try:
        from datasets import Dataset
        ds = Dataset.from_pandas(only_books, preserve_index=False)
        hf_path = os.path.join(args.output_dir, "hf_dataset_books_only")
        ds.save_to_disk(hf_path)
        print(f"Also saved HuggingFace dataset to: {hf_path}")
    except Exception as e:
        print(f"(Optional) HuggingFace dataset not saved: {e}")


if __name__ == "__main__":
    main()
