import pandas as pd

path = "batch_run/manifest.csv"
mf = pd.read_csv(path, dtype=str, keep_default_na=False)

mask = mf["status"] == "failed"
mf.loc[mask, "status"] = "not_submitted"
mf.loc[mask, ["batch_id", "input_file_id", "output_file_id", "error_file_id"]] = ""

mf.to_csv(path, index=False)
print(f"Reset {mask.sum()} failed batches to not_submitted")
