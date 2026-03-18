#!/usr/bin/env python3
import argparse
import os
import json
import pandas as pd
import httpx
from openai import OpenAI

def save_file_content(client: OpenAI, file_id: str, out_path: str) -> None:
    resp = client.files.content(file_id)
    # resp is not bytes; read bytes from it
    data = resp.read()
    with open(out_path, "wb") as f:
        f.write(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    args = ap.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY")

    http_client = httpx.Client(timeout=httpx.Timeout(connect=60.0, read=3600.0, write=3600.0, pool=60.0))
    client = OpenAI(api_key=api_key, http_client=http_client)

    manifest_path = os.path.join(args.run_dir, "manifest.csv")
    mf = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)

    outputs_dir = os.path.join(args.run_dir, "batch_outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    for i, row in mf.iterrows():
        batch_id = str(row["batch_id"]).strip()
        if not batch_id or batch_id == "nan":
            continue

        # If already downloaded, skip
        if row["status"] in ("downloaded",):
            continue

        b = client.batches.retrieve(batch_id)
        data = b.model_dump()
        status = data.get("status")

        mf.loc[i, "status"] = status

        # Record file ids if present
        mf.loc[i, "output_file_id"] = str(data.get("output_file_id") or "")
        mf.loc[i, "error_file_id"] = str(data.get("error_file_id") or "")

        # If completed, download output
        if status == "completed" and data.get("output_file_id"):
            out_path = os.path.join(outputs_dir, f"batch_output_{int(row['batch_idx']):04d}.jsonl")
            save_file_content(client, data["output_file_id"], out_path)
            mf.loc[i, "output_jsonl"] = out_path
            mf.loc[i, "status"] = "downloaded"
            print(f"Downloaded output for batch_idx={row['batch_idx']} -> {out_path}")

        # If failed and error file exists, download it too
        if status == "failed" and data.get("error_file_id"):
            err_path = os.path.join(outputs_dir, f"batch_error_{int(row['batch_idx']):04d}.jsonl")
            save_file_content(client, data["error_file_id"], err_path)
            print(f"Downloaded error file for batch_idx={row['batch_idx']} -> {err_path}")

        mf.to_csv(manifest_path, index=False)

    print("Manifest updated:", manifest_path)

if __name__ == "__main__":
    main()
