"""Passes through 200 m road cells and the per-cell coverage table.

Usage: python segments.py --processed data/processed/v1
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import CELL_DX, CELL_DY

MIN_PASS_S = 3
MIN_PASSES = 5
LOCAL_TZ = "Europe/Lisbon"


def assign_passes(series):
    """One pass id per row, -1 for edge rows and runs shorter than MIN_PASS_S.

    A pass is a maximal run of consecutive non-edge rows with the same trip, chunk and cell.
    Rows must be in series order (trip, then time), as preprocess.py writes them.
    """
    n = len(series)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    keep = ~series["edge"].to_numpy(dtype=bool)
    trip = pd.factorize(series["trip_id"])[0]
    chunk = series["chunk_id"].to_numpy()
    cell = pd.factorize(series["cell_id"])[0]

    changed = np.r_[True, (trip[1:] != trip[:-1]) | (chunk[1:] != chunk[:-1]) | (cell[1:] != cell[:-1])]
    prev_excluded = np.r_[True, ~keep[:-1]]
    starts = keep & (changed | prev_excluded)

    run = np.cumsum(starts) - 1
    run_len = np.bincount(run[keep], minlength=int(starts.sum()))
    long_run = run_len >= MIN_PASS_S
    pass_of_run = np.where(long_run, np.cumsum(long_run) - 1, -1)

    out = np.full(n, -1, dtype=np.int64)
    out[keep] = pass_of_run[run[keep]]
    return out


def cell_table(series, pass_id=None):
    """One row per cell with at least one pass, sorted by n_passes descending, then cell_id."""
    if pass_id is None:
        pass_id = assign_passes(series)
    rows = series.loc[pass_id >= 0, ["cell_id", "trip_id", "vehicle", "t_utc"]].assign(
        pass_id=pass_id[pass_id >= 0],
        day=lambda d: d["t_utc"].dt.tz_convert(LOCAL_TZ).dt.date,
    )
    table = rows.groupby("cell_id").agg(
        n_passes=("pass_id", "nunique"),
        n_trips=("trip_id", "nunique"),
        n_days=("day", "nunique"),
        n_vehicles=("vehicle", "nunique"),
        seconds=("pass_id", "size"),
    ).reset_index()
    grid = table["cell_id"].str.split("_", expand=True).astype(np.int64)
    table.insert(1, "lat_c", (grid[0] + 0.5) * CELL_DY)
    table.insert(2, "lon_c", (grid[1] + 0.5) * CELL_DX)
    table["reportable"] = table["n_passes"] >= MIN_PASSES
    return table.sort_values(["n_passes", "cell_id"], ascending=[False, True], ignore_index=True)


def summarise(series, pass_id, table):
    rep = table[table["reportable"]]
    included = ~series["edge"].to_numpy(dtype=bool)
    in_rep = included & series["cell_id"].isin(rep["cell_id"]).to_numpy()
    return {
        "cells_with_pass": len(table),
        "reportable_cells": len(rep),
        "passes": int(pass_id.max() + 1) if (pass_id >= 0).any() else 0,
        "share_rows_in_reportable": float(in_rep.sum() / included.sum()),
        "passes_median": float(rep["n_passes"].median()),
        "passes_p90": float(rep["n_passes"].quantile(0.9)),
        "reportable_both_vehicles": int((rep["n_vehicles"] == 2).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", default="data/processed/v1")
    args = parser.parse_args()
    processed = Path(args.processed)

    series = pd.read_parquet(processed / "series.parquet")
    pass_id = assign_passes(series)
    table = cell_table(series, pass_id)
    table.to_parquet(processed / "cells.parquet", index=False)

    s = summarise(series, pass_id, table)
    print(f"passes: {s['passes']} (min {MIN_PASS_S} s, edges excluded)")
    print(f"cells with a pass: {s['cells_with_pass']}")
    print(f"reportable cells (>= {MIN_PASSES} passes): {s['reportable_cells']}")
    print(f"non-edge rows in reportable cells: {s['share_rows_in_reportable']:.1%}")
    print(f"passes per reportable cell: median {s['passes_median']:.0f}, p90 {s['passes_p90']:.0f}")
    print(f"reportable cells with both vehicles: {s['reportable_both_vehicles']}")
    print(f"wrote {processed / 'cells.parquet'}")


if __name__ == "__main__":
    main()
