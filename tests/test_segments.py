from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import segments
from preprocess import CELL_DX, CELL_DY

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed" / "v1"
X, Y = "1000_2000", "1000_2001"


def make_series(trips):
    """trips: list of (trip_id, vehicle, start_utc, [(chunk_id, cell_id, n_rows, edge), ...])."""
    frames = []
    for trip_id, vehicle, start, runs in trips:
        rows = [(chunk, cell, edge) for chunk, cell, n, edge in runs for _ in range(n)]
        frames.append(pd.DataFrame({
            "trip_id": trip_id,
            "vehicle": vehicle,
            "chunk_id": [r[0] for r in rows],
            "cell_id": [r[1] for r in rows],
            "edge": [r[2] for r in rows],
            "t_utc": pd.Timestamp(start, tz="UTC") + pd.to_timedelta(np.arange(len(rows)), unit="s"),
        }))
    return pd.concat(frames, ignore_index=True)


def passes(trips):
    return segments.assign_passes(make_series(trips)).tolist()


def test_two_trips_and_reentry_give_separate_passes():
    assert passes([
        ("A", "V1", "2026-07-01", [(0, X, 3, False)]),
        ("B", "V1", "2026-07-02", [(1, X, 3, False)]),
    ]) == [0, 0, 0, 1, 1, 1]
    assert passes([
        ("A", "V1", "2026-07-01", [(0, X, 3, False), (0, Y, 3, False), (0, X, 3, False)]),
    ]) == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_short_runs_are_not_passes():
    assert passes([
        ("A", "V1", "2026-07-01", [(0, X, 2, False), (0, Y, 3, False)]),
    ]) == [-1, -1, 0, 0, 0]


def test_edge_rows_are_excluded_and_split_runs():
    assert passes([
        ("A", "V1", "2026-07-01", [(0, X, 3, False), (0, X, 1, True), (0, X, 3, False)]),
    ]) == [0, 0, 0, -1, 1, 1, 1]
    assert passes([
        ("A", "V1", "2026-07-01", [(0, X, 3, False), (0, X, 1, True), (0, X, 2, False)]),
    ]) == [0, 0, 0, -1, -1, -1]


def test_chunk_change_splits_pass():
    assert passes([
        ("A", "V1", "2026-07-01", [(0, X, 3, False), (1, X, 3, False)]),
    ]) == [0, 0, 0, 1, 1, 1]


def test_cell_table_counts():
    # 2026-07-01 23:30 UTC is 2026-07-02 00:30 in Lisbon, so A and B share a local date.
    series = make_series([
        ("A", "V1", "2026-07-01 23:30", [(0, X, 3, False), (0, Y, 3, False), (0, X, 3, False)]),
        ("B", "V1", "2026-07-02 10:00", [(1, X, 3, False), (1, Y, 3, False), (1, X, 3, False)]),
        ("C", "V2", "2026-07-03 08:00", [(2, X, 3, False), (2, Y, 2, False)]),
    ])
    table = segments.cell_table(series)
    assert table["cell_id"].tolist() == [X, Y]
    assert table["n_passes"].tolist() == [5, 2]
    assert table["n_trips"].tolist() == [3, 2]
    assert table["n_days"].tolist() == [2, 1]
    assert table["n_vehicles"].tolist() == [2, 1]
    assert table["seconds"].tolist() == [15, 6]
    assert table["reportable"].tolist() == [True, False]
    for row in table.itertuples():
        iy, ix = (int(v) for v in row.cell_id.split("_"))
        assert iy * CELL_DY < row.lat_c < (iy + 1) * CELL_DY
        assert ix * CELL_DX < row.lon_c < (ix + 1) * CELL_DX
        assert int(np.floor(row.lat_c / CELL_DY)) == iy and int(np.floor(row.lon_c / CELL_DX)) == ix


def test_real_passes_are_contiguous_single_trip_chunk_cell():
    if not (PROCESSED / "series.parquet").exists():
        pytest.skip(f"{PROCESSED} missing; run preprocess.py first")
    series = pd.read_parquet(PROCESSED / "series.parquet")
    pass_id = segments.assign_passes(series)
    assert len(pass_id) == len(series)
    assert not series["edge"].to_numpy()[pass_id >= 0].any()

    rows = series[pass_id >= 0].assign(pass_id=pass_id[pass_id >= 0])
    g = rows.groupby("pass_id")
    assert (g["trip_id"].nunique() == 1).all()
    assert (g["chunk_id"].nunique() == 1).all()
    assert (g["cell_id"].nunique() == 1).all()
    assert (g.size() >= segments.MIN_PASS_S).all()
    assert g.ngroups == pass_id.max() + 1
    step = rows.groupby("pass_id")["t_utc"].diff().dropna()
    assert (step == pd.Timedelta(seconds=1)).all()
