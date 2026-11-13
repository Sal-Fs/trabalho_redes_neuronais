"""Train one registered model with the shared protocol and save its best checkpoint.

Usage: python train.py --model lstm --seed 0 --test-fold 0 --hparams '{"hidden": 64}'
       python train.py --model linear --overfit-batch
"""
import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import models
from data import get_loaders
from evaluate import metrics, predict
from preprocess import FEATURES, TARGETS

GRAD_CLIP_NORM = 1.0
OVERFIT_STEPS = 300
OVERFIT_LOG_EVERY = 50


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _setup(model_name, hparams, seed, test_fold, lr, weight_decay, batch_size, huber_delta, processed, t_in, t_out):
    seed_everything(seed)
    loaders = get_loaders(processed, test_fold, t_in, t_out, batch_size, seed)
    model = models.build(model_name, len(FEATURES), t_in, t_out, len(TARGETS), **hparams)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    return loaders, model, opt, torch.nn.HuberLoss(delta=huber_delta)


def _step(model, opt, loss_fn, x, y):
    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
    opt.step()
    return loss.item()


def parse_hp(items):
    """['hidden=64', 'cell=gru'] -> {'hidden': 64, 'cell': 'gru'}; values are JSON when they parse, else strings.

    Exists because Windows PowerShell 5.1 strips the inner quotes of --hparams '{"hidden": 64}'.
    """
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--hp expects key=value, got {item!r}")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def run_name(model_name, tag=None):
    if tag is None:
        return model_name
    if not re.fullmatch(r"[A-Za-z0-9_.]+", tag):
        raise ValueError(f"tag {tag!r} may only use letters, digits, '_' and '.'")
    return f"{model_name}-{tag}"


def log_training(row, path):
    """Upsert one training run into the validation log, keyed like results.csv."""
    path = Path(path)
    new = pd.DataFrame([row])
    table = pd.concat([pd.read_csv(path), new], ignore_index=True) if path.exists() else new
    table = table.drop_duplicates(subset=["run", "seed", "test_fold"], keep="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.sort_values(["run", "seed", "test_fold"], kind="stable").round(4).to_csv(path, index=False)


def train(model_name, hparams=None, seed=0, test_fold=0, *, tag=None, epochs=100, patience=10, lr=1e-3,
          weight_decay=0.0, batch_size=256, huber_delta=1.0, processed="data/processed/v1", out="runs", t_in=60,
          t_out=10, train_log=None, log=print):
    """Train with early stopping on validation speed MAE (km/h, observed steps). Returns (checkpoint path, best model).

    `tag` names a hyperparameter configuration, so tuning runs of one model do not overwrite each other.
    """
    hparams = dict(hparams or {})
    run = run_name(model_name, tag)
    args = {"model": model_name, "tag": tag, "hparams": hparams, "seed": seed, "test_fold": test_fold, "epochs": epochs,
            "patience": patience, "lr": lr, "weight_decay": weight_decay, "batch_size": batch_size,
            "huber_delta": huber_delta, "processed": str(processed), "out": str(out), "t_in": t_in, "t_out": t_out}
    (train_dl, val_dl, _, _, _, _), model, opt, loss_fn = _setup(
        model_name, hparams, seed, test_fold, lr, weight_decay, batch_size, huber_delta, processed, t_in, t_out)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"{model_name} fold {test_fold} seed {seed}: {n_params} params, "
        f"{len(train_dl.dataset)} train / {len(val_dl.dataset)} val windows")

    best_val, best_epoch, best_state, stale, history = math.inf, 0, None, 0, []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        t_epoch = time.perf_counter()
        model.train()
        total, n = 0.0, 0
        for x, y, _, _ in train_dl:
            total += _step(model, opt, loss_fn, x, y) * len(x)
            n += len(x)
        pred, true, obs, _, _ = predict(model, val_dl)
        val = metrics(pred, true, obs)["mae_speed"]
        history.append({"epoch": epoch, "train_loss": total / n, "val_mae_kmh": val})
        improved = val < best_val
        if improved:
            best_val, best_epoch, stale = val, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        log(f"epoch {epoch:3d}  train_loss {total / n:.4f}  val_mae_kmh {val:.3f}  "
            f"{time.perf_counter() - t_epoch:.1f}s{'  *' if improved else ''}")
        if stale >= patience:
            break
    train_time_s = time.perf_counter() - t0
    if best_state is None:
        raise RuntimeError(f"validation MAE was never finite over {len(history)} epochs; nothing to save")
    model.load_state_dict(best_state)

    ckpt = {
        "run": run, "model": model_name, "hparams": hparams, "state_dict": best_state, "test_fold": test_fold, "seed": seed,
        "t_in": t_in, "t_out": t_out, "n_features": len(FEATURES), "n_targets": len(TARGETS),
        "best_epoch": best_epoch, "epochs_run": len(history), "best_val_mae_kmh": best_val,
        "train_time_s": train_time_s, "n_params": n_params, "args": args, "history": history,
    }
    path = Path(out) / f"{run}_f{test_fold}_s{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)
    if train_log:
        log_training({
            "run": run, "model": model_name, "seed": seed, "test_fold": test_fold,
            "best_val_mae_kmh": best_val, "best_epoch": best_epoch, "epochs_run": len(history),
            "train_time_s": train_time_s, "n_params": n_params, "lr": lr, "weight_decay": weight_decay,
            "batch_size": batch_size, "hparams": json.dumps(hparams, sort_keys=True), "checkpoint": str(path),
        }, train_log)
    log(f"best epoch {best_epoch}/{len(history)}  val_mae_kmh {best_val:.3f}  train {train_time_s:.1f}s  -> {path}")
    return path, model


def overfit_batch(model_name, hparams=None, seed=0, test_fold=0, *, steps=OVERFIT_STEPS, lr=1e-3, weight_decay=0.0,
                  batch_size=256, huber_delta=1.0, processed="data/processed/v1", t_in=60, t_out=10, log=print):
    """Train on one fixed training batch only. Returns the loss at every step; the last should be near 0."""
    (train_dl, _, _, _, _, _), model, opt, loss_fn = _setup(
        model_name, dict(hparams or {}), seed, test_fold, lr, weight_decay, batch_size, huber_delta, processed,
        t_in, t_out)
    x, y, _, _ = next(iter(train_dl))
    model.train()
    losses = []
    for step in range(1, steps + 1):
        losses.append(_step(model, opt, loss_fn, x, y))
        if step == 1 or step % OVERFIT_LOG_EVERY == 0:
            log(f"step {step:4d}  loss {losses[-1]:.5f}")
    log(f"overfit {model_name} on {len(x)} windows: first loss {losses[0]:.5f}, final {losses[-1]:.5f} "
        f"({losses[-1] / losses[0]:.1%} of first)")
    return losses


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(models.REGISTRY))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-fold", type=int, default=0)
    parser.add_argument("--hp", action="append", default=[], metavar="KEY=VALUE",
                        help="one model hyperparameter, repeatable: --hp hidden=64 --hp dropout=0.1")
    parser.add_argument("--hparams", default="{}", help="JSON object passed to the model constructor")
    parser.add_argument("--tag", help="name of this hyperparameter configuration, e.g. h64; part of the run name")
    parser.add_argument("--train-log", default="results/train_log.csv", help="validation log of every training run")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--processed", default="data/processed/v1")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--overfit-batch", action="store_true", help="memorise one training batch; no checkpoint")
    args = parser.parse_args()
    try:
        hparams = json.loads(args.hparams)
    except json.JSONDecodeError as e:
        parser.error(f"--hparams is not valid JSON: {e}")
    if not isinstance(hparams, dict):
        parser.error("--hparams must be a JSON object")
    try:
        hparams.update(parse_hp(args.hp))
    except ValueError as e:
        parser.error(str(e))

    common = dict(lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size,
                  huber_delta=args.huber_delta, processed=args.processed)
    if args.overfit_batch:
        overfit_batch(args.model, hparams, args.seed, args.test_fold, **common)
    else:
        train(args.model, hparams, args.seed, args.test_fold, tag=args.tag, epochs=args.epochs,
              patience=args.patience, out=args.out, train_log=args.train_log, **common)


if __name__ == "__main__":
    main()
