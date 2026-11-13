import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data
import preprocess

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed" / "v1"
CAUSAL_COLS = [*data.FEATURES, "lat", "lon", "heading_deg", "cell_id", "dist_from_start_m", "ev_green", "ev_overspeed"]


def epoch_s(t_utc):
    return ((t_utc - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()


@pytest.fixture(scope="session")
def series():
    if not (PROCESSED / "series.parquet").exists():
        pytest.skip(f"{PROCESSED} missing; run preprocess.py first")
    return data.load_series(PROCESSED)


@pytest.fixture(scope="session")
def meta(series):
    return json.loads((PROCESSED / "meta.json").read_text())


@pytest.fixture(scope="session")
def loaders(series):
    return data.get_loaders(PROCESSED, test_fold=0)


@pytest.fixture(scope="session")
def raw():
    raw_dir = os.environ.get("IAMGR_RAW")
    if not raw_dir:
        pytest.skip("set IAMGR_RAW to the raw telemetry directory to run raw-data tests")
    return preprocess.load_raw(raw_dir)[0]


@pytest.mark.parametrize("test_fold", range(data.K_FOLDS))
def test_split_trip_sets_are_disjoint_and_folds_cover_all_trips(series, test_fold):
    split = data.make_split(series, test_fold=test_fold)
    trip = series["trip_id"].to_numpy()
    train, val, test = (set(trip[split.train]), set(trip[split.val]), set(trip[split.test]))
    assert train and val and test
    assert not (train & val) and not (train & test) and not (val & test)
    assert set(series.loc[series["fold"] == test_fold, "trip_id"]) >= test
    assert split.val_fold == (test_fold + 1) % data.K_FOLDS
    assert sorted(series["fold"].unique()) == list(range(data.K_FOLDS))
    trips = pd.read_parquet(PROCESSED / "trips.parquet")
    assert set(trips["trip_id"]) == set(series["trip_id"])
    assert trips.groupby("trip_id")["fold"].nunique().max() == 1


def test_every_window_span_lies_in_one_chunk_one_trip_on_consecutive_seconds(series):
    split = data.make_split(series, test_fold=0)
    anchors = np.concatenate([split.train, split.val, split.test])
    offsets = np.arange(-split.t_in + 1, split.t_out + 1)
    rows = anchors[:, None] + offsets[None, :]
    chunk = series["chunk_id"].to_numpy()[rows]
    trip = series["trip_id"].to_numpy()[rows]
    t = epoch_s(series["t_utc"])[rows]
    assert (chunk == chunk[:, :1]).all()
    assert (trip == trip[:, :1]).all()
    assert (np.diff(t, axis=1) == 1).all()
    assert (series["obs"].to_numpy()[anchors] == 1).all()
    assert (series["speed_kmh"].to_numpy()[rows].max(axis=1) >= 5.0).all()


def cut_candidates(series):
    """Observed seconds where truncating the raw data still rebuilds the same trip prefix.

    At least 100 s into their chunk (the truncated chunk survives the 70 s minimum), at least 700 m
    into the trip (the prefix passes the 500 m trip filter), moving (not trimmed), not the trip's last row.
    """
    t = epoch_s(series["t_utc"])
    chunk_start = epoch_s(series.groupby("chunk_id")["t_utc"].transform("min"))
    last_of_trip = series["trip_id"].ne(series["trip_id"].shift(-1)).to_numpy()
    eligible = ((series["obs"] == 1).to_numpy() & (series["speed_kmh"] > 0).to_numpy()
                & (t - chunk_start >= 100) & (series["dist_from_start_m"] >= 700).to_numpy() & ~last_of_trip)
    return np.flatnonzero(eligible)


def pick_cuts(series):
    """Row indices: ~40% and ~80% through five spread trips, plus slow seconds (speed < 5 km/h),
    where heading is held rather than observed and a lookahead would show."""
    candidates = cut_candidates(series)
    trip = series["trip_id"].to_numpy()
    trip_ids = sorted(set(trip[candidates]))
    rows = []
    for trip_id in trip_ids[:: max(1, len(trip_ids) // 5)]:
        in_trip = candidates[trip[candidates] == trip_id]
        rows += [in_trip[int(q * (len(in_trip) - 1))] for q in (0.4, 0.8)]
    slow = candidates[series["speed_kmh"].to_numpy()[candidates] < preprocess.HEADING_MIN_SPEED_KMH]
    rows += list(slow[np.linspace(0, len(slow) - 1, min(len(slow), 8)).astype(int)])
    return sorted(set(rows))


def test_features_at_or_before_an_observed_second_ignore_later_raw_records(series, raw):
    raw_second = raw["timestamp_ms"] // 1000
    t_all = epoch_s(series["t_utc"])
    cuts = pick_cuts(series)
    assert len(cuts) >= 15
    for row in cuts:
        trip_id, vehicle, cut = series["trip_id"].iloc[row], series["vehicle"].iloc[row], int(t_all[row])
        full = series[series["trip_id"] == trip_id].reset_index(drop=True)
        start = epoch_s(full["t_utc"])[0]
        truncated = raw[(raw["vehicle"] == vehicle) & (raw_second <= cut)]
        trips = preprocess.split_trips(preprocess.collapse_seconds(truncated))
        match = [trip for trip in trips if trip["t"].iloc[0] <= start <= trip["t"].iloc[-1]]
        assert len(match) == 1, f"{trip_id} cut at +{cut - start}s: trip not rebuilt"
        rebuilt, _ = preprocess.build_trip(match[0])

        before = full[epoch_s(full["t_utc"]) <= cut].reset_index(drop=True)
        assert rebuilt["t"].iloc[-1] == cut
        assert (epoch_s(before["t_utc"]) == rebuilt["t"].to_numpy()).all()
        pd.testing.assert_frame_equal(
            rebuilt[CAUSAL_COLS], before[CAUSAL_COLS], check_exact=True, check_dtype=False,
            obj=f"{trip_id} cut at +{cut - start}s")
        # Same chunk boundaries: global chunk ids map one-to-one onto rebuilt local chunk indices.
        assert (pd.factorize(before["chunk_id"])[0] == rebuilt["chunk"].to_numpy()).all()


def test_scaler_speed_median_is_fitted_on_train_trips_only(loaders):
    _, _, _, scaler, series, split = loaders
    train_folds = set(range(data.K_FOLDS)) - {split.test_fold, split.val_fold}
    train_median = series.loc[series["fold"].isin(train_folds), "speed_kmh"].median()
    speed = data.FEATURES.index("speed_kmh")
    for vehicle in ("V1", "V2"):
        assert scaler.center[vehicle][speed] == pytest.approx(train_median, abs=1e-9)
    assert train_median != pytest.approx(series["speed_kmh"].median(), abs=1e-6)


def test_scaler_accelerometer_stats_are_per_vehicle(loaders):
    _, _, _, scaler, series, split = loaders
    train = series[~series["fold"].isin({split.test_fold, split.val_fold})]
    acc_x = data.FEATURES.index("acc_x_mg")
    for vehicle in ("V1", "V2"):
        assert scaler.center[vehicle][acc_x] == train.loc[train["vehicle"] == vehicle, "acc_x_mg"].median()
    assert scaler.center["V1"][acc_x] != scaler.center["V2"][acc_x]
    obs = data.FEATURES.index("obs")
    assert scaler.center["V1"][obs] == 0.0 and scaler.scale["V1"][obs] == 1.0


def test_target_steps_align_with_dataset_targets(loaders):
    _, _, test_dl, scaler, series, split = loaders
    ds = test_dl.dataset
    picks = [0, len(ds) // 3, len(ds) // 2, len(ds) - 1]
    anchors = np.array([int(ds[i][3]) for i in picks])
    steps = data.target_steps(series, anchors, t_out=split.t_out)
    assert len(steps) == len(anchors) * split.t_out
    assert steps["h"].tolist()[: split.t_out] == list(range(1, split.t_out + 1))

    first = steps[steps["h"] == 1].reset_index(drop=True)
    assert (first["anchor"].to_numpy() == anchors).all()
    assert ((first["t_utc"] - series["t_utc"].iloc[anchors].reset_index(drop=True)) == pd.Timedelta(seconds=1)).all()

    y = np.stack([ds[i][1].numpy() for i in picks])
    assert y.shape == (len(picks), split.t_out, 2)
    speed = scaler.inverse_targets(y)[..., 0].ravel()
    expected = series["speed_kmh"].to_numpy()[(anchors[:, None] + np.arange(1, split.t_out + 1)).ravel()]
    np.testing.assert_allclose(speed, expected, atol=1e-3)
    np.testing.assert_array_equal(
        steps["obs"].to_numpy().reshape(len(picks), split.t_out).astype(bool),
        np.stack([ds[i][2].numpy() for i in picks]))


def test_window_tensors_have_documented_shapes(loaders):
    train_dl, _, _, _, _, split = loaders
    x, y, y_obs, anchor = next(iter(train_dl))
    assert tuple(x.shape[1:]) == (split.t_in, len(data.FEATURES)) and str(x.dtype) == "torch.float32"
    assert tuple(y.shape[1:]) == (split.t_out, 2) and str(y.dtype) == "torch.float32"
    assert tuple(y_obs.shape[1:]) == (split.t_out,) and str(y_obs.dtype) == "torch.bool"
    assert str(anchor.dtype) == "torch.int64"


@pytest.mark.parametrize("bad", [-1, 7, 1.5])
def test_get_loaders_rejects_out_of_range_fold(series, bad):
    with pytest.raises(ValueError, match="test_fold must be an integer in 0..6"):
        data.get_loaders(PROCESSED, test_fold=bad)


def test_no_invalid_fix_feeds_an_observed_second(series, meta, raw):
    assert meta["invalid_fix_rows_used"] == 0
    second = raw["timestamp_ms"] // 1000
    valid = raw[raw["satellites"] >= preprocess.MIN_SATELLITES]
    last_valid = valid.assign(t=second[valid.index]).groupby(["vehicle", "t"])["speed_kmh"].last()
    observed = series[series["obs"] == 1]
    keys = pd.MultiIndex.from_arrays([observed["vehicle"], epoch_s(observed["t_utc"])])
    assert keys.isin(last_valid.index).all()
    np.testing.assert_array_equal(observed["speed_kmh"].to_numpy(), last_valid.loc[keys].to_numpy())


def test_series_holds_no_imei(series):
    assert "imei" not in series.columns
    fifteen_digits = re.compile(r"\d{15}")
    for col in series.columns:
        values = series[col]
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            assert not (values.abs() >= 1e14).any(), col
        else:
            assert not values.astype(str).str.contains(fifteen_digits).any(), col
