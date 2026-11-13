"""Shared data loading: 1 Hz series, train-only robust scaling, trip-level splits and window datasets.

The model predicts the speed change from the anchor second over the next t_out seconds, scaled by its
train IQR. Acceleration is derived from the predicted speeds, so one loss term carries the whole target.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from preprocess import FEATURES, K_FOLDS, TARGETS

EVAL_COLS = ("speed_kmh", "accel_ms2")
PER_VEHICLE = ("acc_x_mg", "acc_y_mg", "acc_z_mg")
UNSCALED = ("obs",)
INPUT_CLIP = 10.0
STEP_COLS = ("trip_id", "vehicle", "t_utc", "lat", "lon", "cell_id", "heading_deg", "edge", "obs")


def load_series(processed_dir="data/processed/v1"):
    return pd.read_parquet(Path(processed_dir) / "series.parquet")


@dataclass(frozen=True)
class Scaler:
    """Inputs: (x - median) / IQR, clipped to +-INPUT_CLIP; `center`/`scale` map vehicle -> array over FEATURES.
    Target: speed change from the anchor divided by `target_scale` (km/h)."""
    center: dict
    scale: dict
    target_scale: float

    def transform(self, series):
        vehicles = series["vehicle"].to_numpy()
        unknown = set(np.unique(vehicles)) - set(self.center)
        if unknown:
            raise ValueError(f"scaler has no statistics for vehicles {sorted(unknown)}")
        x = series[list(FEATURES)].to_numpy(dtype=np.float64)
        for vehicle in self.center:
            rows = vehicles == vehicle
            x[rows] = (x[rows] - self.center[vehicle]) / self.scale[vehicle]
        return np.clip(x, -INPUT_CLIP, INPUT_CLIP).astype(np.float32)


def _robust_stats(values):
    q25, q50, q75 = np.nanpercentile(values, [25, 50, 75])
    iqr = q75 - q25
    return q50, (iqr if iqr > 0 else 1.0)


def speed_changes(speed, anchors, t_out):
    """[n, t_out] speed at a+1..a+t_out minus speed at the anchor a (km/h)."""
    anchors = np.asarray(anchors, dtype=np.int64)
    return speed[anchors[:, None] + np.arange(1, t_out + 1)[None, :]] - speed[anchors][:, None]


def fit_scaler(series, train_mask, train_anchors, t_out):
    train = series[np.asarray(train_mask, dtype=bool)]
    if train.empty:
        raise ValueError("train_mask selects no rows")
    global_stats = {f: _robust_stats(train[f].to_numpy(dtype=float)) for f in FEATURES}
    center, scale = {}, {}
    for vehicle in sorted(series["vehicle"].unique()):
        rows = train[train["vehicle"] == vehicle]
        stats = []
        for f in FEATURES:
            if f in UNSCALED:
                stats.append((0.0, 1.0))
            elif f in PER_VEHICLE:
                if rows.empty:
                    raise ValueError(f"no train rows for vehicle {vehicle}")
                stats.append(_robust_stats(rows[f].to_numpy(dtype=float)))
            else:
                stats.append(global_stats[f])
        center[vehicle] = np.array([c for c, _ in stats])
        scale[vehicle] = np.array([s for _, s in stats])
    speed = series["speed_kmh"].to_numpy(dtype=np.float64)
    _, target_scale = _robust_stats(speed_changes(speed, train_anchors, t_out))
    return Scaler(center=center, scale=scale, target_scale=float(target_scale))


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    test_fold: int
    val_fold: int
    t_in: int
    t_out: int


def _check_fold(test_fold):
    if not isinstance(test_fold, (int, np.integer)) or not 0 <= test_fold < K_FOLDS:
        raise ValueError(f"test_fold must be an integer in 0..{K_FOLDS - 1}, got {test_fold!r}")


def make_split(series, test_fold=0, t_in=60, t_out=10, min_speed_kmh=5.0):
    """Anchor row indices per split. A window is rows a-t_in+1 .. a (input) and a+1 .. a+t_out (target).

    The anchor is an observed second, the whole span lies in one chunk, and the input (never the target)
    reaches min_speed_kmh, so no window is kept or dropped because of what happens after the anchor.
    """
    _check_fold(test_fold)
    n = len(series)
    chunk = series["chunk_id"].to_numpy()
    a = np.arange(t_in - 1, n - t_out)
    # Rows of one chunk are contiguous and 1 s apart, so equal chunk ids at both ends cover the span.
    same_chunk = chunk[a - t_in + 1] == chunk[a + t_out]
    input_max_speed = series["speed_kmh"].rolling(t_in).max().to_numpy()[a]
    keep = same_chunk & (series["obs"].to_numpy()[a] == 1) & (input_max_speed >= min_speed_kmh)
    anchors = a[keep]

    val_fold = (test_fold + 1) % K_FOLDS
    fold = series["fold"].to_numpy()[anchors]
    return Split(
        train=anchors[(fold != test_fold) & (fold != val_fold)],
        val=anchors[fold == val_fold],
        test=anchors[fold == test_fold],
        test_fold=test_fold, val_fold=val_fold, t_in=t_in, t_out=t_out,
    )


class WindowDataset(Dataset):
    """Items: x [t_in, F] scaled, y [t_out, 1] scaled speed change, y_obs [t_out] bool, anchor."""

    def __init__(self, x, series, anchors, t_in, t_out, target_scale):
        self.x = x
        self.speed = series["speed_kmh"].to_numpy(dtype=np.float64)
        self.accel = series["accel_ms2"].to_numpy(dtype=np.float64)
        self.obs = series["obs"].to_numpy().astype(bool)
        self.anchors = np.asarray(anchors, dtype=np.int64)
        self.t_in, self.t_out, self.target_scale = t_in, t_out, target_scale

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, i):
        a = int(self.anchors[i])
        y = speed_changes(self.speed, [a], self.t_out)[0] / self.target_scale
        return (
            torch.from_numpy(self.x[a - self.t_in + 1: a + 1]),
            torch.from_numpy(y.astype(np.float32)[:, None]),
            torch.from_numpy(self.obs[a + 1: a + 1 + self.t_out]),
            torch.tensor(a, dtype=torch.int64),
        )

    def decode(self, y, anchors):
        """Model output [n, t_out, 1] -> [n, t_out, 2] speed (km/h) and acceleration (m/s2)."""
        base = self.speed[np.asarray(anchors, dtype=np.int64)][:, None]
        speed = base + np.asarray(y, dtype=np.float64)[..., 0] * self.target_scale
        accel = np.diff(np.concatenate([base, speed], axis=1), axis=1) / 3.6
        return np.stack([speed, accel], axis=-1)

    def truth(self, anchors):
        """Observed values [n, t_out, 2] (speed km/h, acceleration m/s2) and the observed mask [n, t_out]."""
        rows = np.asarray(anchors, dtype=np.int64)[:, None] + np.arange(1, self.t_out + 1)[None, :]
        return np.stack([self.speed[rows], self.accel[rows]], axis=-1), self.obs[rows]


def get_loaders(processed_dir="data/processed/v1", test_fold=0, t_in=60, t_out=10, batch_size=256, seed=0):
    _check_fold(test_fold)
    series = load_series(processed_dir)
    split = make_split(series, test_fold, t_in, t_out)
    train_folds = set(range(K_FOLDS)) - {split.test_fold, split.val_fold}
    scaler = fit_scaler(series, series["fold"].isin(train_folds).to_numpy(), split.train, t_out)
    x = scaler.transform(series)

    def loader(anchors, shuffle):
        ds = WindowDataset(x, series, anchors, t_in, t_out, scaler.target_scale)
        gen = torch.Generator().manual_seed(seed) if shuffle else None
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen)

    return loader(split.train, True), loader(split.val, False), loader(split.test, False), scaler, series, split


def target_steps(series, anchors, t_out=10):
    """One row per (anchor, h), in the row-major order of predictions shaped [len(anchors), t_out]."""
    anchors = np.asarray(anchors, dtype=np.int64)
    h = np.arange(1, t_out + 1)
    rows = (anchors[:, None] + h[None, :]).ravel()
    out = series.iloc[rows][list(STEP_COLS)].reset_index(drop=True)
    out.insert(0, "h", np.tile(h, len(anchors)))
    out.insert(0, "anchor", np.repeat(anchors, t_out))
    return out
