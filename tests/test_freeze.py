import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import freeze

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed" / "v1"


def tables():
    series = pd.DataFrame({
        "trip_id": pd.array(["V1_000"] * 3 + ["V2_001"] * 3, dtype="string"),
        "fold": np.array([0, 0, 0, 1, 1, 1], dtype="int8"),
        "speed_kmh": [10.0, 12.5, 15.0, 0.0, 3.0, 7.0],
        # Raw coordinates have 7 decimals, so many sit exactly on a 6-decimal rounding boundary.
        "lat": [40.1234565, 40.1234575, 40.1234585, 40.2000005, 40.2000015, 40.2000025],
        "dist_from_start_m": [0.0, 3.5, 7.25, 0.0, 0.8, 2.75],
    })
    trips = pd.DataFrame({"trip_id": ["V1_000", "V2_001"], "distance_km": [0.00725, 0.00275]})
    return series, trips


def write(path, series, trips):
    path.mkdir()
    series.to_parquet(path / "series.parquet")
    trips.to_parquet(path / "trips.parquet")
    (path / "meta.json").write_text(json.dumps({"version": "v1"}))
    return path


def check(monkeypatch, capsys, tmp_path, local_series, local_trips=None):
    """Freeze the reference tables, then check the local ones as `python freeze.py` would."""
    series, trips = tables()
    frozen = write(tmp_path / "frozen", series, trips)
    local = write(tmp_path / "local", local_series, trips if local_trips is None else local_trips)
    monkeypatch.setattr(freeze, "FINGERPRINT_FILE", tmp_path / "data_fingerprint.json")
    monkeypatch.setattr(sys, "argv", ["freeze.py", "--processed", str(frozen), "--write"])
    freeze.main()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["freeze.py", "--processed", str(local)])
    try:
        freeze.main()
        code = 0
    except SystemExit as stop:
        code = stop.code
    return code, capsys.readouterr().out.strip().splitlines()


def test_last_bit_differences_between_machines_still_match(monkeypatch, capsys, tmp_path):
    series, _ = tables()
    lat = series["lat"].to_numpy()
    series["lat"] = np.nextafter(lat, np.where(np.arange(len(lat)) % 2 == 0, np.inf, -np.inf))
    series["dist_from_start_m"] = series["dist_from_start_m"].replace(0.0, -0.0)
    series["trip_id"] = series["trip_id"].astype(object)

    assert check(monkeypatch, capsys, tmp_path, series) == (0, ["data match frozen v1"])


def test_changed_value_names_its_column(monkeypatch, capsys, tmp_path):
    series, _ = tables()
    series.loc[1, "speed_kmh"] = 13.5

    assert check(monkeypatch, capsys, tmp_path, series) == (
        1, ["series.speed_kmh: values differ (sum 48.5 vs frozen 47.5, missing 0 vs 0)"])


def test_reordered_values_are_caught(monkeypatch, capsys, tmp_path):
    series, _ = tables()
    series["speed_kmh"] = series["speed_kmh"].to_numpy()[[1, 0, 2, 3, 4, 5]]

    assert check(monkeypatch, capsys, tmp_path, series) == (
        1, ["series.speed_kmh: values differ (sum 47.5 vs frozen 47.5, missing 0 vs 0)"])


def test_changed_fold_names_its_column(monkeypatch, capsys, tmp_path):
    series, _ = tables()
    series.loc[3, "fold"] = 2

    assert check(monkeypatch, capsys, tmp_path, series) == (1, ["series.fold: values differ"])


def test_missing_row_is_reported_per_table(monkeypatch, capsys, tmp_path):
    series, trips = tables()

    assert check(monkeypatch, capsys, tmp_path, series.iloc[:5], trips.iloc[:1]) == (
        1, ["series: rows 5 vs frozen 6", "trips: rows 1 vs frozen 2"])


def test_local_data_match_the_frozen_version():
    if not (PROCESSED / "series.parquet").exists():
        pytest.skip(f"{PROCESSED} missing; run preprocess.py first")
    frozen = json.loads(freeze.FINGERPRINT_FILE.read_text())
    assert freeze.differences(freeze.fingerprint(PROCESSED), frozen) == []
