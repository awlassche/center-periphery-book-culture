#!/usr/bin/env python3
import argparse
import os
import time
import pandas as pd
import httpx
from openai import OpenAI

IN_FLIGHT_STATUSES = {"submitted", "validating", "in_progress"}

def load_manifest(path: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def save_manifest(mf: pd.DataFrame, path: str) -> None:
    mf.to_csv(path, index=False)

def refresh_statuses(client: OpenAI, mf: pd.DataFrame, manifest_path: str) -> pd.DataFrame:
    """
    For rows that have a batch_id and are not already downloaded, refresh status from API.
    Saves manifest as it goes so you can interrupt safely.
    """
    for i, row in mf.iterrows():
        batch_id = (row.get("batch_id") or "").strip()
        status = (row.get("status") or "").strip()

        if not batch_id:
            continue
        if status == "downloaded":
            continue

        try:
            b = client.batches.retrieve(batch_id)
            data = b.model_dump()
            new_status = (data.get("status") or "").strip()

            mf.loc[i, "status"] = new_status
            mf.loc[i, "output_file_id"] = str(data.get("output_file_id") or "")
            mf.loc[i, "error_file_id"]  = str(data.get("error_file_id") or "")

        except Exception as e:
            # Don't crash the whole loop on a transient API issue
            mf.loc[i, "status_note"] = f"refresh_error: {repr(e)}"

        # checkpoint frequently
        save_manifest(mf, manifest_path)

    return mf

def count_in_flight(mf: pd.DataFrame) -> int:
    return sum((mf["status"].str.strip()).isin(IN_FLIGHT_STATUSES))

def find_next_to_submit(mf: pd.DataFrame):
    """
    Return index of next row to submit, or None.
    """
    candidates = mf[(mf["status"].str.strip().isin(["not_submitted", "submit_failed", "failed", ""]))].copy()
    if candidates.empty:
        return None
    # Choose smallest batch_idx first
    candidates["batch_idx_num"] = candidates["batch_idx"].astype(float)
    candidates = candidates.sort_values("batch_idx_num")
    return int(candidates.index[0])

def submit_one(client: OpenAI, mf: pd.DataFrame, i: int, manifest_path: str, completion_window: str) -> pd.DataFrame:
    input_jsonl = mf.loc[i, "input_jsonl"]
    batch_idx = int(float(mf.loc[i, "batch_idx"]))

    print(f"\nSubmitting batch_idx={batch_idx} file={input_jsonl}")

    try:
        uploaded = client.files.create(file=open(input_jsonl, "rb"), purpose="batch")
        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/chat/completions",
            completion_window=completion_window,
        )

        mf.loc[i, "input_file_id"] = uploaded.id
        mf.loc[i, "batch_id"] = batch.id
        mf.loc[i, "status"] = "submitted"
        mf.loc[i, "submit_error"] = ""
        mf.loc[i, "status_note"] = ""

        save_manifest(mf, manifest_path)

        print(f"  uploaded: {uploaded.id}")
        print(f"  batch_id:  {batch.id}")

    except Exception as e:
        mf.loc[i, "status"] = "submit_failed"
        mf.loc[i, "submit_error"] = repr(e)
        save_manifest(mf, manifest_path)
        print(f"  ✗ submit failed: {repr(e)}")

    return mf

def all_done(mf: pd.DataFrame) -> bool:
    """
    'Done' means: nothing left that is not_submitted/submit_failed/failed and nothing in flight.
    Note: you may still need to run your download script to turn 'completed' into 'downloaded'.
    """
    pending = (mf["status"].str.strip().isin(["not_submitted", "submit_failed", "failed", ""]))
    inflight = (mf["status"].str.strip().isin(list(IN_FLIGHT_STATUSES)))
    return (not pending.any()) and (not inflight.any())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--max_in_flight", type=int, default=2, help="How many batches may be validating/in_progress/submitted")
    ap.add_argument("--poll_seconds", type=int, default=120, help="How often to refresh statuses + try submitting more")
    ap.add_argument("--completion_window", default="24h")
    args = ap.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY")

    # Big timeouts help with file upload
    http_client = httpx.Client(timeout=httpx.Timeout(connect=60.0, read=3600.0, write=3600.0, pool=60.0))
    client = OpenAI(api_key=api_key, http_client=http_client)

    manifest_path = os.path.join(args.run_dir, "manifest.csv")
    mf = load_manifest(manifest_path)

    print(f"Auto-submitter starting. max_in_flight={args.max_in_flight}, poll_seconds={args.poll_seconds}")
    print(f"Manifest: {manifest_path}")

    while True:
        mf = load_manifest(manifest_path)

        # 1) Refresh statuses from API so we submit based on reality
        mf = refresh_statuses(client, mf, manifest_path)

        inflight = count_in_flight(mf)
        print(f"\nIn-flight: {inflight} / {args.max_in_flight}")

        # 2) If we have capacity, submit batches until we reach max_in_flight
        while inflight < args.max_in_flight:
            mf = load_manifest(manifest_path)  # reload to keep consistent
            next_i = find_next_to_submit(mf)
            if next_i is None:
                break

            mf = submit_one(client, mf, next_i, manifest_path, args.completion_window)
            inflight = count_in_flight(mf)

        # 3) Stop condition
        mf = load_manifest(manifest_path)
        if all_done(mf):
            print("\nAll batches are submitted and none are in-flight. (You may still need to download outputs.)")
            break

        print(f"Sleeping {args.poll_seconds}s...")
        time.sleep(args.poll_seconds)

if __name__ == "__main__":
    main()
