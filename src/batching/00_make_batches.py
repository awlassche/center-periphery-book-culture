#!/usr/bin/env python3
import argparse
import json
import os
import math
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--out_dir", default="batch_run")
    ap.add_argument("--prompt_file", required=True)
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--requests_per_batch", type=int, default=1000)
    ap.add_argument("--max_tokens", type=int, default=600)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--text_col", default="text")
    ap.add_argument("--id_col", default="id")
    ap.add_argument("--date_col", default="date")  # optional
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    batch_inputs_dir = os.path.join(args.out_dir, "batch_inputs")
    os.makedirs(batch_inputs_dir, exist_ok=True)

    with open(args.prompt_file, "r", encoding="utf-8") as f:
        system_prompt = f.read()

    df = pd.read_csv(args.input_csv, index_col=0)
    if args.id_col not in df.columns or args.text_col not in df.columns:
        raise ValueError(f"Input must contain columns '{args.id_col}' and '{args.text_col}'")

    # Keep only needed cols (date optional)
    keep_cols = [args.id_col, args.text_col]
    if args.date_col in df.columns:
        keep_cols.append(args.date_col)
    df = df[keep_cols].dropna(subset=[args.id_col, args.text_col]).copy()

    df[args.id_col] = df[args.id_col].astype(str)

    n = len(df)
    b = args.requests_per_batch
    n_batches = math.ceil(n / b)

    manifest_rows = []

    for batch_idx in range(n_batches):
        start = batch_idx * b
        end = min((batch_idx + 1) * b, n)
        chunk = df.iloc[start:end]

        input_path = os.path.join(batch_inputs_dir, f"batch_input_{batch_idx:04d}.jsonl")

        with open(input_path, "w", encoding="utf-8") as out:
            for _, row in chunk.iterrows():
                article_id = str(row[args.id_col])
                text = str(row[args.text_col])

                req = {
                    "custom_id": article_id,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": args.model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": text},
                        ],
                        "temperature": args.temperature,
                        "max_tokens": args.max_tokens,
                    }
                }
                out.write(json.dumps(req, ensure_ascii=False) + "\n")

        manifest_rows.append({
            "batch_idx": batch_idx,
            "input_jsonl": input_path,
            "n_requests": len(chunk),
            "batch_id": "",
            "status": "not_submitted",
            "input_file_id": "",
            "output_file_id": "",
            "error_file_id": "",
            "output_jsonl": "",
        })

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = os.path.join(args.out_dir, "manifest.csv")
    manifest.to_csv(manifest_path, index=False)

    print(f"Wrote {n_batches} batch files to: {batch_inputs_dir}")
    print(f"Manifest: {manifest_path}")

if __name__ == "__main__":
    main()
