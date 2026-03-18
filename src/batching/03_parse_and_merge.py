#!/usr/bin/env python3
import argparse
import json
import os
import re
import pandas as pd

NO_BOOK = "NO_BOOK"

def norm(s: str) -> str:
    s = "" if s is None else str(s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return s

import re

def norm_val(s: str) -> str:
    s = "" if s is None else str(s)

    # Normalize line endings
    s = s.replace("\r\n", "\n").replace("\r", "\n")

    # Replace tabs/newlines with spaces
    s = s.replace("\t", " ").replace("\n", " ")

    # Remove literal backslash-n sequences
    s = s.replace("\\n", " ")

    # Trim whitespace
    s = s.strip()

    # Strip any leading/trailing quote characters (even if unbalanced)
    # Includes straight quotes and a couple common curly ones
    quote_chars = '"\'“”‘’'
    while s and s[0] in quote_chars:
        s = s[1:].strip()
    while s and s[-1] in quote_chars:
        s = s[:-1].strip()

    # Collapse internal whitespace
    s = re.sub(r"\s+", " ", s)

    return s


def is_no_book(v: str) -> bool:
    v = norm_val(v).upper()
    return v in {"NO_BOOK", "NO BOOK", "NO_BOOKS", "NO BOOKS"} or v.startswith("NO_BOOK")

FIELD_RE = {
    "title": re.compile(r"(?im)^\s*title\s*:\s*(.+?)\s*$"),
    "author": re.compile(r"(?im)^\s*author\s*:\s*(.+?)\s*$"),
    "sender": re.compile(r"(?im)^\s*sender\s*:\s*(.+?)\s*$"),
    "category": re.compile(r"(?im)^\s*category\s*:\s*(.+?)\s*$"),
    "subscription": re.compile(r"(?im)^\s*subscription\s*:\s*(.+?)\s*$"),
}

TITLE_START_RE = re.compile(r"(?im)^\s*title\s*:\s*", re.MULTILINE)

def force_no_book_row(article_id: str, reason: str = ""):
    return {
        "id": article_id,
        "title": NO_BOOK,
        "author": NO_BOOK,
        "sender": NO_BOOK,
        "category": NO_BOOK,
        "subscription": NO_BOOK,
        "parse_mode": reason or "no_book",
    }

INLINE_KEYS_RE = re.compile(r"(?i)\b(author|sender|category|subscription)\s*:")

def parse_inline_kv(line: str) -> dict:
    """
    Parse a single-line format like:
    title: X; author: Y; sender: Z; category: book; subscription: yes
    Works even if there are extra spaces or tabs.
    """
    line = norm(line)

    # Make it easier: replace tabs/newlines with spaces
    line = line.replace("\t", " ").replace("\n", " ")
    line = re.sub(r"\s+", " ", line).strip()

    # Split on ; but keep robustness if someone used " ; " etc.
    parts = [p.strip() for p in line.split(";") if p.strip()]

    kv = {}
    for p in parts:
        if ":" not in p:
            continue
        k, v = p.split(":", 1)
        k = norm_val(k).lower()
        v = norm_val(v)
        kv[k] = v

    # Normalize keys we care about
    out = {
        "title": kv.get("title", ""),
        "author": kv.get("author", ""),
        "sender": kv.get("sender", ""),
        "category": kv.get("category", ""),
        "subscription": kv.get("subscription", ""),
    }
    return out


def parse_content_to_rows(article_id: str, content: str):
    """
    Robust parser:
    - Allows leading spaces
    - Allows blank lines between fields
    - Supports multiple title blocks per article
    """
    content = norm(content)

    # Find starts of each title block
    starts = [m.start() for m in TITLE_START_RE.finditer(content)]
    if not starts:
        # No 'title:' at all → treat as no book
        return [force_no_book_row(article_id, reason="no_title_field")]

    # Split into blocks from each title: to next title: (or end)
    blocks = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(content)
        blocks.append(content[s:e])

    rows = []
    for b in blocks:
        extracted = {}
        for field, rx in FIELD_RE.items():
            m = rx.search(b)
            extracted[field] = norm_val(m.group(1)) if m else ""

        if not extracted["title"]:
            continue

        if ";" in b and re.search(r"(?i)\btitle\s*:", b) and re.search(r"(?i)\bauthor\s*:", b):
            inline = parse_inline_kv(b)
            if inline["title"]:
                extracted.update(inline)


        # ✅ NEW: fix one-line "title: ...; author: ..." cases
        if INLINE_KEYS_RE.search(extracted["title"]):
            inline = parse_inline_kv(extracted["title"])
            if not inline["title"]:
                m = re.split(r"(?i)\bauthor\s*:", extracted["title"], maxsplit=1)
                inline["title"] = norm_val(m[0])
            extracted.update(inline)


        # If this block is explicitly NO_BOOK → return single NO_BOOK row for this article
        if is_no_book(extracted["title"]):
            return [force_no_book_row(article_id, reason="explicit_no_book")]

        # Fill missing fields with your sentinels if you want
        if not extracted["author"]:
            extracted["author"] = "NO_AUTHOR"
        if not extracted["sender"]:
            extracted["sender"] = "NO_SENDER"
        if not extracted["category"]:
            extracted["category"] = "other"
        if not extracted["subscription"]:
            extracted["subscription"] = "unclear"

        rows.append({
            "id": article_id,
            "title": extracted["title"],
            "author": extracted["author"],
            "sender": extracted["sender"],
            "category": extracted["category"],
            "subscription": extracted["subscription"].lower(),
            "parse_mode": "block",
        })

    # If we saw title: fields but failed to parse any usable blocks, flag it
    if not rows:
        return [force_no_book_row(article_id, reason="unparsed_title_blocks")]

    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--id_col", default="id")
    ap.add_argument("--date_col", default="date")
    ap.add_argument("--text_col", default="text")
    args = ap.parse_args()

    manifest_path = os.path.join(args.run_dir, "manifest.csv")
    mf = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)

    out_files = mf[mf["status"].str.strip() == "downloaded"]["output_jsonl"].dropna().tolist()
    print(f"Downloaded batch output files found: {len(out_files)}")
    if not out_files:
        raise RuntimeError("No downloaded outputs found yet.")

    extracted_rows = []
    n_lines = 0
    n_missing_choices = 0

    for path in out_files:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                n_lines += 1
                obj = json.loads(line)

                article_id = str(obj.get("custom_id", "")).strip()
                resp = obj.get("response", {})
                body = resp.get("body", {}) if isinstance(resp, dict) else {}
                choices = body.get("choices", [])

                if not choices:
                    n_missing_choices += 1
                    extracted_rows.append(force_no_book_row(article_id, reason="no_choices"))
                    continue

                content = choices[0]["message"]["content"]
                extracted_rows.extend(parse_content_to_rows(article_id, content))

    extracted = pd.DataFrame(extracted_rows)
    print(f"Batch lines read: {n_lines}")
    print(f"Lines with missing choices: {n_missing_choices}")
    print(f"Extracted rows total: {len(extracted)}")
    print("\nparse_mode counts:")
    print(extracted["parse_mode"].value_counts(dropna=False).to_string())

    # Merge back metadata
    base = pd.read_csv(args.input_csv, index_col=0)
    base[args.id_col] = base[args.id_col].astype(str)

    meta_cols = [args.id_col]
    if args.date_col in base.columns:
        meta_cols.append(args.date_col)
    if args.text_col in base.columns:
        meta_cols.append(args.text_col)

    meta = base[meta_cols].drop_duplicates(subset=[args.id_col]).rename(columns={args.id_col: "id"})
    final = extracted.merge(meta, on="id", how="left")

    out_dir = os.path.join(args.run_dir, "final")
    os.makedirs(out_dir, exist_ok=True)

    full_parquet = os.path.join(out_dir, "books_full.parquet")
    full_csv = os.path.join(out_dir, "books_full.csv")
    final.to_parquet(full_parquet, index=False)
    final.to_csv(full_csv, index=False)

    only_books = final[~final["title"].apply(is_no_book)].copy()
    print(f"\nOnly books rows: {len(only_books)}")

    if len(only_books) > 0:
        print("\nSample titles:")
        print(only_books[["id","title"]].head(10).to_string(index=False))

    only_parquet = os.path.join(out_dir, "books_only.parquet")
    only_csv = os.path.join(out_dir, "books_only.csv")
    only_books.to_parquet(only_parquet, index=False)
    only_books.to_csv(only_csv, index=False)

    print("\nSaved:")
    print(" ", full_parquet)
    print(" ", only_parquet)

if __name__ == "__main__":
    main()
