"""Evaluate checkpoints and baselines on the test fold and upsert one row each into results/results.csv.

Usage:
  python evaluate.py --baselines --test-fold 0
  python evaluate.py runs/lstm_f0_s0.pt [more .pt ...] [--save-steps]
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import models
from data import get_loaders, load_series, make_split, target_steps
from preprocess import TARGETS

KEY = ["run", "seed", "test_fold"]
HEAD_COLS = [*KEY, "model", "n_params", "train_time_s", "infer_ms_per_window", "best_epoch",
             "mae_speed", "rmse_speed", "mae_accel", "rmse_accel"]
TAIL_COLS = ["n_windows", "n_obs_steps", "hparams", "evaluated_utc"]
PRINT_COLS = [*KEY, "mae_speed", "rmse_speed", "mae_accel", "rmse_accel", "n_obs_steps", "infer_ms_per_window"]


def _mae(err):
    return float(np.abs(err).mean()) if err.size else float("nan")


def _rmse(err):
    return float(np.sqrt((err ** 2).mean())) if err.size else float("nan")


def metrics(pred, true, obs):
    """Errors on unscaled [n, t_out, 2] arrays (speed km/h, accel m/s2), over observed target steps only."""
    err = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    obs = np.asarray(obs, dtype=bool)
    speed, accel = err[..., 0], err[..., 1]
    out = {
        "mae_speed": _mae(speed[obs]), "rmse_speed": _rmse(speed[obs]),
        "mae_accel": _mae(accel[obs]), "rmse_accel": _rmse(accel[obs]),
    }
    for h in range(err.shape[1]):
        out[f"mae_speed_h{h + 1}"] = _mae(speed[:, h][obs[:, h]])
    out["n_windows"] = int(err.shape[0])
    out["n_obs_steps"] = int(obs.sum())
    return out


def _target_rows(anchors, t_out):
    return np.asarray(anchors, dtype=np.int64)[:, None] + np.arange(1, t_out + 1)[None, :]


def observed_targets(series, anchors, t_out):
    """Unscaled targets [n, t_out, 2] and the observed mask [n, t_out], read straight from the series."""
    rows = _target_rows(anchors, t_out)
    return series[list(TARGETS)].to_numpy(dtype=np.float64)[rows], series["obs"].to_numpy()[rows].astype(bool)


def persistence(series, anchors, t_out):
    anchors = np.asarray(anchors, dtype=np.int64)
    pred = np.zeros((len(anchors), t_out, 2))
    pred[..., 0] = series["speed_kmh"].to_numpy(dtype=np.float64)[anchors][:, None]
    return pred


def constant_accel(series, anchors, t_out):
    """Extrapolate the slope from the previous observed second of the same chunk to the anchor.

    Rows of a chunk are contiguous and 1 s apart (data.make_split relies on the same fact), so the row
    distance is the time distance.
    """
    anchors = np.asarray(anchors, dtype=np.int64)
    speed = series["speed_kmh"].to_numpy(dtype=np.float64)
    chunk = series["chunk_id"].to_numpy()
    obs_rows = np.flatnonzero(series["obs"].to_numpy() == 1)
    i = np.searchsorted(obs_rows, anchors) - 1
    prev = obs_rows[np.maximum(i, 0)]
    has_prev = (i >= 0) & (chunk[prev] == chunk[anchors])
    slope_kmh_s = np.where(has_prev, (speed[anchors] - speed[prev]) / np.maximum(anchors - prev, 1), 0.0)
    h = np.arange(1, t_out + 1)
    pred = np.empty((len(anchors), t_out, 2))
    pred[..., 0] = np.clip(speed[anchors][:, None] + slope_kmh_s[:, None] * h[None, :], 0.0, None)
    pred[..., 1] = (slope_kmh_s / 3.6)[:, None]
    return pred


BASELINES = {"persistence": persistence, "constant_accel": constant_accel}


def predict(model, loader, scaler):
    """Unscaled (pred, true, obs, anchors, infer_ms_per_window) in loader order.

    infer_ms_per_window is the wall time of the forward passes alone divided by the number of windows.
    """
    model.eval()
    preds, trues, masks, anchors = [], [], [], []
    forward_s = 0.0
    with torch.no_grad():
        for x, y, y_obs, anchor in loader:
            t0 = time.perf_counter()
            out = model(x)
            forward_s += time.perf_counter() - t0
            preds.append(out.numpy())
            trues.append(y.numpy())
            masks.append(y_obs.numpy())
            anchors.append(anchor.numpy())
    anchors = np.concatenate(anchors)
    return (scaler.inverse_targets(np.concatenate(preds)), scaler.inverse_targets(np.concatenate(trues)),
            np.concatenate(masks), anchors, 1000.0 * forward_s / max(len(anchors), 1))


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = models.build(ckpt["model"], ckpt["n_features"], ckpt["t_in"], ckpt["t_out"], ckpt["n_targets"],
                         **ckpt["hparams"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def result_row(model, seed, test_fold, m, *, run=None, n_params=0, train_time_s=None, infer_ms_per_window=None,
               best_epoch=None, hparams=None):
    return {"run": run or model, "seed": seed, "test_fold": test_fold, "model": model, "n_params": n_params,
            "train_time_s": train_time_s, "infer_ms_per_window": infer_ms_per_window, "best_epoch": best_epoch,
            **m, "hparams": json.dumps(hparams or {}, sort_keys=True),
            "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def _columns(cols):
    horizons = sorted((c for c in cols if c.startswith("mae_speed_h")), key=lambda c: int(c[len("mae_speed_h"):]))
    return [*HEAD_COLS, *horizons, *TAIL_COLS]


def upsert_results(rows, path):
    """Write rows into the CSV at `path`, replacing any row with the same (run, seed, test_fold)."""
    path = Path(path)
    new = pd.DataFrame(rows)
    table = pd.concat([pd.read_csv(path), new], ignore_index=True) if path.exists() else new
    table = table.drop_duplicates(subset=KEY, keep="last").sort_values(KEY, kind="stable")
    table = table[_columns(table.columns)].round(4)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return new[_columns(new.columns)].round(4)


def save_steps(series, anchors, pred, true, t_out, path):
    steps = target_steps(series, anchors, t_out)
    steps["pred_speed_kmh"] = pred[..., 0].ravel()
    steps["pred_accel_ms2"] = pred[..., 1].ravel()
    steps["true_speed_kmh"] = true[..., 0].ravel()
    steps["true_accel_ms2"] = true[..., 1].ravel()
    steps["resid_speed_kmh"] = steps["true_speed_kmh"] - steps["pred_speed_kmh"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    steps.to_parquet(path, index=False)


def evaluate_baselines(processed, test_fold, t_in=60, t_out=10, steps_dir=None):
    series = load_series(processed)
    anchors = make_split(series, test_fold, t_in, t_out).test
    true, obs = observed_targets(series, anchors, t_out)
    rows = []
    for name, baseline in BASELINES.items():
        pred = baseline(series, anchors, t_out)
        rows.append(result_row(name, 0, test_fold, metrics(pred, true, obs)))
        if steps_dir:
            save_steps(series, anchors, pred, true, t_out, Path(steps_dir) / f"{name}_f{test_fold}_s0.parquet")
    return rows


def evaluate_checkpoint(path, processed, steps_dir=None):
    model, ckpt = load_checkpoint(path)
    t_out = ckpt["t_out"]
    _, _, test_dl, scaler, series, _ = get_loaders(processed, ckpt["test_fold"], ckpt["t_in"], t_out, seed=ckpt["seed"])
    pred, _, _, anchors, infer_ms = predict(model, test_dl, scaler)
    # Truth from the series in float64, the same source the baselines use.
    true, obs = observed_targets(series, anchors, t_out)
    if steps_dir:
        save_steps(series, anchors, pred, true, t_out, Path(steps_dir) / f"{Path(path).stem}.parquet")
    return result_row(ckpt["model"], ckpt["seed"], ckpt["test_fold"], metrics(pred, true, obs),
                      run=ckpt.get("run"), n_params=ckpt["n_params"], train_time_s=ckpt["train_time_s"], infer_ms_per_window=infer_ms,
                      best_epoch=ckpt["best_epoch"], hparams=ckpt["hparams"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoints", nargs="*", help="checkpoint files written by train.py")
    parser.add_argument("--baselines", action="store_true", help="evaluate persistence and constant acceleration")
    parser.add_argument("--test-fold", type=int, default=0, help="test fold for --baselines")
    parser.add_argument("--save-steps", action="store_true", help="also write per-step predictions to results/steps")
    parser.add_argument("--processed", default="data/processed/v1")
    parser.add_argument("--results", default="results/results.csv")
    parser.add_argument("--steps-dir", default="results/steps")
    args = parser.parse_args()
    if not args.baselines and not args.checkpoints:
        parser.error("give checkpoint paths, --baselines, or both")

    steps_dir = args.steps_dir if args.save_steps else None
    rows = evaluate_baselines(args.processed, args.test_fold, steps_dir=steps_dir) if args.baselines else []
    rows += [evaluate_checkpoint(p, args.processed, steps_dir) for p in args.checkpoints]
    written = upsert_results(rows, args.results)
    with pd.option_context("display.width", 200):
        print(written[PRINT_COLS].to_string(index=False, na_rep=""))
    print(f"wrote {len(written)} row(s) to {args.results}" + (f"; steps in {steps_dir}" if steps_dir else ""))


if __name__ == "__main__":
    main()
