"""Check that local processed data match the frozen version agreed by the group.

python freeze.py            compare data/processed/v1 with data_fingerprint.json (exit 1 on mismatch)
python freeze.py --write    record the current data as the frozen version (after the group agrees)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FINGERPRINT_FILE = Path(__file__).resolve().parent / "data_fingerprint.json"
TABLES = ("series", "trips")
FLOAT_DECIMALS = 6


def table_hash(df):
    # Rounded floats and plain object strings keep the hash equal across pandas/pyarrow versions,
    # where the parquet bytes themselves are not.
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].round(FLOAT_DECIMALS)
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].astype("int64")
        elif pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype(object)
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def fingerprint(processed_dir):
    processed_dir = Path(processed_dir)
    meta = json.loads((processed_dir / "meta.json").read_text())
    out = {"version": meta["version"]}
    for name in TABLES:
        df = pd.read_parquet(processed_dir / f"{name}.parquet")
        out[name] = {"rows": len(df), "columns": list(df.columns), "sha256": table_hash(df)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", default="data/processed/v1")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    current = fingerprint(args.processed)
    if args.write:
        FINGERPRINT_FILE.write_text(json.dumps(current, indent=2) + "\n")
        print(f"recorded {current['version']} in {FINGERPRINT_FILE.name}")
        return
    frozen = json.loads(FINGERPRINT_FILE.read_text())
    if current == frozen:
        print(f"data match frozen {frozen['version']}")
        return
    for name in TABLES:
        if current[name] != frozen[name]:
            print(f"{name}: rows {current[name]['rows']} vs frozen {frozen[name]['rows']}, hash differs")
    sys.exit(1)


if __name__ == "__main__":
    main()
