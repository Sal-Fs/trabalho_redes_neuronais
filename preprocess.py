"""Turn raw Teltonika telemetry CSVs into a 1 Hz, trip-split, fold-assigned dataset.

Usage: python preprocess.py --raw data/raw --out data/processed/v1
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ("speed_kmh", "accel_ms2", "yaw_rate_dps", "acc_x_mg", "acc_y_mg", "acc_z_mg", "obs", "since_obs_s")
TARGETS = ("speed_kmh", "accel_ms2")
K_FOLDS = 7
VERSION = "v1"
MIN_SATELLITES = 4
TRIP_GAP_S = 300
TRIP_MIN_DURATION_S = 120
TRIP_MIN_DISTANCE_M = 500.0
CHUNK_GAP_S = 30
STOP_GAP_S = 120
CHUNK_MIN_LEN_S = 70
HEADING_MIN_SPEED_KMH = 5.0
YAW_CLIP_DPS = 45.0
EDGE_M = 300.0
LAT0 = 40.6
CELL_M = 200.0
CELL_DY = CELL_M / 111320
CELL_DX = CELL_M / (111320 * np.cos(np.radians(LAT0)))
EARTH_R_M = 6371008.8

IO_KEYS = {"17": "acc_x_mg", "18": "acc_y_mg", "19": "acc_z_mg", "253": "green_type", "255": "overspeed"}
GPS_COLS = ["speed_kmh", "lat", "lon", "angle_deg", "satellites"]
ACC_COLS = ["acc_x_mg", "acc_y_mg", "acc_z_mg"]
SERIES_COLS = [
    "trip_id", "vehicle", "chunk_id", "fold", "t_utc", "speed_kmh", "accel_ms2", "yaw_rate_dps",
    "acc_x_mg", "acc_y_mg", "acc_z_mg", "obs", "since_obs_s", "lat", "lon", "heading_deg", "cell_id",
    "dist_from_start_m", "dist_to_end_m", "edge", "ev_green", "ev_overspeed",
]


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R_M * np.arcsin(np.sqrt(a))


def load_raw(raw_dir):
    """All CSVs concatenated, io_json parsed, IMEI replaced by V1/V2, sorted by (vehicle, timestamp_ms)."""
    files = sorted(Path(raw_dir).glob("telemetry_*.csv"))
    if not files:
        raise SystemExit(f"no telemetry_*.csv files in {raw_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    counts = df["imei"].value_counts()
    if len(counts) != 2:
        raise SystemExit(f"expected 2 vehicles, found {len(counts)}")
    # Ties broken by IMEI value so the mapping is stable across runs.
    order = sorted(counts.index, key=lambda imei: (-counts[imei], imei))
    df["vehicle"] = df["imei"].map({imei: f"V{i + 1}" for i, imei in enumerate(order)})

    io = pd.DataFrame([json.loads(s) for s in df["io_json"]], index=df.index)
    for key, col in IO_KEYS.items():
        df[col] = pd.to_numeric(io[key], errors="coerce") if key in io else np.nan

    df = df.rename(columns={"latitude": "lat", "longitude": "lon"})
    keep = ["vehicle", "timestamp_ms", *GPS_COLS, *ACC_COLS, "green_type", "overspeed"]
    df = df[keep].sort_values(["vehicle", "timestamp_ms"], kind="stable").reset_index(drop=True)
    file_hashes = {f.name: hashlib.sha256(f"{f.name}:{f.stat().st_size}".encode()).hexdigest() for f in files}
    return df, file_hashes


def collapse_seconds(raw):
    """One record per (vehicle, whole second). GPS fields come from the last valid fix in that second only."""
    df = raw.assign(t=raw["timestamp_ms"] // 1000)
    valid = df["satellites"] >= MIN_SATELLITES
    df[GPS_COLS] = df[GPS_COLS].astype(float).where(valid)
    df["valid"] = valid
    df["ev_green"] = df["green_type"].fillna(0)
    df["ev_overspeed"] = df["overspeed"].notna().astype(int)
    g = df.groupby(["vehicle", "t"], sort=True)
    out = g[GPS_COLS + ACC_COLS].last()
    out["valid"] = g["valid"].any()
    out[["ev_green", "ev_overspeed"]] = g[["ev_green", "ev_overspeed"]].max().astype(int)
    return out.reset_index()


def split_trips(records):
    """Per-vehicle records -> trimmed trip record frames that pass the duration and distance filters."""
    trips = []
    for _, v in records.groupby("vehicle", sort=True):
        v = v.sort_values("t")
        trip_no = (v["t"].diff() > TRIP_GAP_S).cumsum()
        for _, trip in v.groupby(trip_no, sort=True):
            moving = trip["valid"] & (trip["speed_kmh"] > 0)
            if not moving.any():
                continue
            pos = np.flatnonzero(moving.to_numpy())
            trip = trip.iloc[pos[0]: pos[-1] + 1]
            fixes = trip[trip["valid"]]
            distance = haversine_m(fixes["lat"].to_numpy()[:-1], fixes["lon"].to_numpy()[:-1],
                                   fixes["lat"].to_numpy()[1:], fixes["lon"].to_numpy()[1:]).sum()
            if trip["t"].iloc[-1] - trip["t"].iloc[0] >= TRIP_MIN_DURATION_S and distance >= TRIP_MIN_DISTANCE_M:
                trips.append(trip.reset_index(drop=True))
    return trips


def chunk_bounds(t_valid, speed_valid):
    """(start, end) index pairs into the valid observations; a chunk breaks on a long gap that is not a stop."""
    gap = np.diff(t_valid)
    stop = (gap <= STOP_GAP_S) & (speed_valid[:-1] == 0) & (speed_valid[1:] == 0)
    breaks = np.flatnonzero((gap > CHUNK_GAP_S) & ~stop) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(t_valid)] - 1
    return list(zip(starts, ends))


def resample_chunk(obs, acc_t, acc_vals, ev):
    """Valid observations of one chunk -> 1 Hz frame from first to last observation.

    Every value at an observed second depends only on records at or before it:
    interpolation brackets are both observations <= t and differences are backward.
    """
    t_obs = obs["t"].to_numpy()
    grid = np.arange(t_obs[0], t_obs[-1] + 1)
    speed_obs = obs["speed_kmh"].to_numpy()
    speed = np.interp(grid, t_obs, speed_obs)

    # Heading anchors: observed heading when moving; held from the previous anchor when slow,
    # so no grid second interpolates towards a heading observed after the next fix.
    angle = np.where(speed_obs >= HEADING_MIN_SPEED_KMH, obs["angle_deg"].to_numpy(), np.nan)
    moving = ~np.isnan(angle)
    unwrapped = np.full(len(angle), np.nan)
    if moving.any():
        unwrapped[moving] = np.unwrap(angle[moving], period=360.0)
        unwrapped = pd.Series(unwrapped).ffill().to_numpy()
    known = ~np.isnan(unwrapped)
    heading_u = np.full(len(grid), np.nan)
    if known.any():
        after_first = grid >= t_obs[known][0]
        heading_u[after_first] = np.interp(grid[after_first], t_obs[known], unwrapped[known])

    yaw = np.r_[0.0, np.diff(heading_u)]
    yaw = np.where(np.isnan(yaw) | (speed < HEADING_MIN_SPEED_KMH), 0.0, yaw)

    last_obs = np.searchsorted(t_obs, grid, side="right") - 1
    last_acc = np.searchsorted(acc_t, grid, side="right") - 1
    acc = np.where((last_acc >= 0)[:, None], acc_vals[np.maximum(last_acc, 0)], np.nan)
    ev_at = ev.reindex(grid, fill_value=0)

    return pd.DataFrame({
        "t": grid,
        "speed_kmh": speed,
        "accel_ms2": np.r_[0.0, np.diff(speed)] / 3.6,
        "yaw_rate_dps": np.clip(yaw, -YAW_CLIP_DPS, YAW_CLIP_DPS),
        "acc_x_mg": acc[:, 0], "acc_y_mg": acc[:, 1], "acc_z_mg": acc[:, 2],
        "obs": np.isin(grid, t_obs).astype(np.int8),
        "since_obs_s": (grid - t_obs[last_obs]).astype(np.int32),
        "lat": np.interp(grid, t_obs, obs["lat"].to_numpy()),
        "lon": np.interp(grid, t_obs, obs["lon"].to_numpy()),
        "heading_deg": np.mod(heading_u, 360.0),
        "ev_green": ev_at["ev_green"].to_numpy().astype(np.int8),
        "ev_overspeed": ev_at["ev_overspeed"].to_numpy().astype(np.int8),
    })


def build_trip(trip):
    """Trimmed trip records -> (1 Hz frame with a local `chunk` index, number of invalid fixes used as anchors)."""
    obs_all = trip[trip["valid"]]
    has_acc = trip[ACC_COLS].notna().all(axis=1)
    acc_t = trip.loc[has_acc, "t"].to_numpy()
    acc_vals = trip.loc[has_acc, ACC_COLS].to_numpy(dtype=float)
    ev = trip.set_index("t")[["ev_green", "ev_overspeed"]]

    frames, invalid_used = [], 0
    for start, end in chunk_bounds(obs_all["t"].to_numpy(), obs_all["speed_kmh"].to_numpy()):
        obs = obs_all.iloc[start: end + 1]
        if obs["t"].iloc[-1] - obs["t"].iloc[0] + 1 < CHUNK_MIN_LEN_S:
            continue
        invalid_used += int((obs["satellites"] < MIN_SATELLITES).sum())
        frames.append(resample_chunk(obs, acc_t, acc_vals, ev).assign(chunk=len(frames)))
    if not frames:
        return None, invalid_used

    out = pd.concat(frames, ignore_index=True)
    lat, lon = out["lat"].to_numpy(), out["lon"].to_numpy()
    step = np.r_[0.0, haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])]
    out["dist_from_start_m"] = np.cumsum(step)
    out["dist_to_end_m"] = out["dist_from_start_m"].iloc[-1] - out["dist_from_start_m"]
    out["edge"] = (out["dist_from_start_m"] < EDGE_M) | (out["dist_to_end_m"] < EDGE_M)
    out["cell_id"] = (np.floor(lat / CELL_DY).astype(np.int64).astype(str) + "_"
                      + np.floor(lon / CELL_DX).astype(np.int64).astype(str))
    out["t_utc"] = pd.to_datetime(out["t"], unit="s", utc=True)
    return out, invalid_used


def assign_folds(trips):
    """Greedy per-vehicle balancing of moving seconds over K folds; deterministic."""
    folds = {}
    for _, v in trips.groupby("vehicle", sort=True):
        totals = np.zeros(K_FOLDS)
        for row in v.sort_values(["moving_s", "trip_id"], ascending=[False, True]).itertuples():
            k = int(np.argmin(totals))
            folds[row.trip_id] = k
            totals[k] += row.moving_s
    return trips["trip_id"].map(folds).astype(int)


def run(raw_dir, out_dir):
    raw, file_hashes = load_raw(raw_dir)
    records = collapse_seconds(raw)

    built, invalid_used = [], 0
    for trip in split_trips(records):
        series, n_invalid = build_trip(trip)
        invalid_used += n_invalid
        if series is not None:
            built.append((trip, series))

    per_vehicle_k = {}
    trip_rows, series_frames = [], []
    for trip, series in built:
        vehicle = trip["vehicle"].iloc[0]
        k = per_vehicle_k.get(vehicle, 0)
        per_vehicle_k[vehicle] = k + 1
        trip_id = f"{vehicle}_{k:03d}"
        series_frames.append(series.assign(trip_id=trip_id, vehicle=vehicle))
        trip_rows.append({
            "trip_id": trip_id, "vehicle": vehicle,
            "start_utc": pd.to_datetime(trip["t"].iloc[0], unit="s", utc=True),
            "duration_s": int(trip["t"].iloc[-1] - trip["t"].iloc[0]),
            "distance_km": float(series["dist_from_start_m"].iloc[-1]) / 1000,
            "n_obs": int(series["obs"].sum()),
            "n_chunks": int(series["chunk"].nunique()),
            "moving_s": int((series["speed_kmh"] >= HEADING_MIN_SPEED_KMH).sum()),
        })

    trips = pd.DataFrame(trip_rows)
    trips["fold"] = assign_folds(trips)
    series = pd.concat(series_frames, ignore_index=True)
    series = series.sort_values(["trip_id", "t"], kind="stable").reset_index(drop=True)
    series["chunk_id"] = series.groupby(["trip_id", "chunk"], sort=False).ngroup()
    series["fold"] = series["trip_id"].map(trips.set_index("trip_id")["fold"]).astype(np.int8)
    series = series[SERIES_COLS]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    series.to_parquet(out_dir / "series.parquet", index=False)
    trips[["trip_id", "vehicle", "fold", "start_utc", "duration_s", "distance_km", "n_obs", "n_chunks"]].to_parquet(
        out_dir / "trips.parquet", index=False)

    def counts(by):
        g = series.groupby(by)
        return {str(key): {"rows": int(len(s)), "trips": int(s["trip_id"].nunique()),
                           "chunks": int(s["chunk_id"].nunique())} for key, s in g}

    moving_h = (trips.groupby("fold")["moving_s"].sum() / 3600).round(3)
    meta = {
        "version": VERSION,
        "thresholds": {
            "min_satellites": MIN_SATELLITES, "trip_gap_s": TRIP_GAP_S,
            "trip_min_duration_s": TRIP_MIN_DURATION_S, "trip_min_distance_m": TRIP_MIN_DISTANCE_M,
            "chunk_gap_s": CHUNK_GAP_S, "stop_gap_s": STOP_GAP_S, "chunk_min_len_s": CHUNK_MIN_LEN_S,
            "heading_min_speed_kmh": HEADING_MIN_SPEED_KMH, "yaw_clip_dps": YAW_CLIP_DPS, "edge_m": EDGE_M,
        },
        "lat0": LAT0, "cell_m": CELL_M, "cell_dy_deg": CELL_DY, "cell_dx_deg": CELL_DX,
        "k_folds": K_FOLDS, "features": list(FEATURES), "targets": list(TARGETS),
        "raw_rows": int(len(raw)), "collapsed_records": int(len(records)),
        "invalid_fix_rows_used": invalid_used,
        "acc_missing_rows": int(series[ACC_COLS].isna().any(axis=1).sum()),
        "per_vehicle": counts("vehicle"), "per_fold": counts("fold"),
        "moving_hours_per_fold": {str(k): float(h) for k, h in moving_h.items()},
        "raw_files_sha256_name_size": file_hashes,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"raw rows {len(raw)} -> per-second records {len(records)} -> 1 Hz rows {len(series)}")
    print("trips kept: " + ", ".join(f"{v} {n}" for v, n in trips["vehicle"].value_counts().sort_index().items()))
    print(f"chunks {series['chunk_id'].nunique()}, invalid fixes used {invalid_used}, "
          f"rows with missing accelerometer {meta['acc_missing_rows']}")
    print("moving hours per fold: " + ", ".join(f"{k}: {h:.2f}" for k, h in moving_h.items()))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/processed/v1")
    args = parser.parse_args()
    run(args.raw, args.out)


if __name__ == "__main__":
    main()
