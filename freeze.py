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
# Interpolation and trigonometry can differ in the last bit between Windows, Mac and Linux, and the raw
# 7-decimal coordinates sit on rounding boundaries, so floats are compared by sums within a tolerance.
REL_TOL = 1e-9


def column_print(s):
    if pd.api.types.is_float_dtype(s):
        x = s.to_numpy(dtype=np.float64)
        known = ~np.isnan(x)
        position = np.arange(1, len(x) + 1) / len(x)
        return {"missing": int((~known).sum()), "sum": float(x[known].sum()),
                "position_sum": float((x * position)[known].sum()), "abs_sum": float(np.abs(x[known]).sum())}
    if pd.api.types.is_datetime64_any_dtype(s):
        s = s.astype("int64")
    elif pd.api.types.is_string_dtype(s):
        s = s.astype(object)
    row_hashes = pd.util.hash_pandas_object(s, index=False).to_numpy(dtype=np.uint64)
    return {"sha256": hashlib.sha256(row_hashes.tobytes()).hexdigest()}


def fingerprint(processed_dir):
    processed_dir = Path(processed_dir)
    meta = json.loads((processed_dir / "meta.json").read_text())
    out = {"version": meta["version"]}
    for name in TABLES:
        df = pd.read_parquet(processed_dir / f"{name}.parquet")
        out[name] = {"rows": len(df), "columns": {col: column_print(df[col]) for col in df.columns}}
    return out


def same_column(cur, ref):
    if "sha256" in ref or "sha256" in cur:
        return cur == ref
    tol = REL_TOL * ref["abs_sum"]
    return cur["missing"] == ref["missing"] and all(
        abs(cur[k] - ref[k]) <= tol for k in ("sum", "position_sum", "abs_sum"))


def differences(current, frozen):
    if current["version"] != frozen["version"]:
        return [f"version {current['version']} vs frozen {frozen['version']}"]
    out = []
    for name in TABLES:
        cur, ref = current[name], frozen[name]
        if cur["rows"] != ref["rows"]:
            out.append(f"{name}: rows {cur['rows']} vs frozen {ref['rows']}")
        elif list(cur["columns"]) != list(ref["columns"]):
            out.append(f"{name}: columns {list(cur['columns'])} vs frozen {list(ref['columns'])}")
        else:
            for col, c in cur["columns"].items():
                r = ref["columns"][col]
                if same_column(c, r):
                    continue
                if "sum" in c and "sum" in r:
                    out.append(f"{name}.{col}: values differ (sum {c['sum']:.12g} vs frozen {r['sum']:.12g}, "
                               f"missing {c['missing']} vs {r['missing']})")
                else:
                    out.append(f"{name}.{col}: values differ")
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
    found = differences(current, frozen)
    if not found:
        print(f"data match frozen {frozen['version']}")
        return
    print("\n".join(found))
    sys.exit(1)


if __name__ == "__main__":
    main()
