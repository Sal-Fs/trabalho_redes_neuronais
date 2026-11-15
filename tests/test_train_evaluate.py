import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import evaluate
import models
import train
from data import get_loaders

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed" / "v1"


@pytest.fixture
def processed():
    if not (PROCESSED / "series.parquet").exists():
        pytest.skip(f"{PROCESSED} missing; run preprocess.py first")
    return PROCESSED


def test_metrics_use_only_observed_steps():
    true = np.zeros((2, 2, 2))
    pred = np.array([[[1.0, 0.5], [100.0, 50.0]],
                     [[-3.0, 0.0], [2.0, -1.0]]])
    obs = np.array([[True, False], [True, True]])

    m = evaluate.metrics(pred, true, obs)

    assert m["mae_speed"] == pytest.approx(2.0)
    assert m["rmse_speed"] == pytest.approx(math.sqrt(14 / 3))
    assert m["mae_accel"] == pytest.approx(0.5)
    assert m["rmse_accel"] == pytest.approx(math.sqrt(1.25 / 3))
    assert m["mae_speed_h1"] == pytest.approx(2.0)
    assert m["mae_speed_h2"] == pytest.approx(2.0)
    assert (m["n_windows"], m["n_obs_steps"]) == (2, 3)

    pred[0, 1] = [-999.0, 999.0]
    assert evaluate.metrics(pred, true, obs) == m


@pytest.fixture
def tiny_series():
    return pd.DataFrame({
        "chunk_id": [0] * 5 + [1] * 5 + [2] * 5,
        "speed_kmh": [10, 12, 14, 16, 18, 20, 21, 22, 23, 24, 7, 5.5, 4, 3, 2],
        "obs": [1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0],
    })


ANCHORS = np.array([4, 5, 7, 12])


def test_persistence_holds_anchor_speed(tiny_series):
    pred = evaluate.persistence(tiny_series, ANCHORS, 3)

    np.testing.assert_array_equal(pred[..., 0], [[18] * 3, [20] * 3, [22] * 3, [4] * 3])
    np.testing.assert_array_equal(pred[..., 1], np.zeros((4, 3)))


def test_constant_accel_extrapolates_within_chunk(tiny_series):
    pred = evaluate.constant_accel(tiny_series, ANCHORS, 3)

    # anchor 5 starts chunk 1; its previous observation (row 4) is in chunk 0, so slope 0.
    # anchor 12 falls at 1.5 km/h per s and is clipped at 0 on the third step.
    np.testing.assert_allclose(pred[..., 0], [[20, 22, 24], [20, 20, 20], [23, 24, 25], [2.5, 1.0, 0.0]])
    np.testing.assert_allclose(pred[..., 1], np.array([[2], [0], [1], [-1.5]]) / 3.6 * np.ones((1, 3)))


def test_constant_accel_ignores_rows_after_anchor(tiny_series):
    future = tiny_series.copy()
    future.loc[13:, "speed_kmh"] = 80.0
    future.loc[13:, "obs"] = 1

    np.testing.assert_array_equal(evaluate.constant_accel(future, ANCHORS, 3),
                                  evaluate.constant_accel(tiny_series, ANCHORS, 3))


def test_checkpoint_roundtrip_reproduces_predictions(processed, tmp_path):
    path, trained = train.train("linear", seed=0, test_fold=0, epochs=2, processed=processed, out=tmp_path,
                                log=lambda _: None)

    assert path == tmp_path / "linear_f0_s0.pt"
    reloaded, ckpt = evaluate.load_checkpoint(path)
    assert ckpt["n_params"] == 8 * 60 * 10 * 1 + 10 * 1
    assert ckpt["epochs_run"] == 2 and len(ckpt["history"]) == 2
    assert ckpt["best_epoch"] in (1, 2)
    assert ckpt["best_val_mae_kmh"] == min(h["val_mae_kmh"] for h in ckpt["history"])
    assert (ckpt["model"], ckpt["seed"], ckpt["test_fold"], ckpt["t_in"], ckpt["t_out"]) == ("linear", 0, 0, 60, 10)
    assert (ckpt["n_features"], ckpt["n_targets"], ckpt["hparams"]) == (8, 1, {})
    assert ckpt["train_time_s"] > 0
    assert ckpt["args"]["epochs"] == 2

    _, _, test_dl, scaler, _, _ = get_loaders(processed, test_fold=0)
    pred_mem, true, obs, anchors, infer_ms = evaluate.predict(trained, test_dl)
    pred_disk, _, _, anchors_disk, _ = evaluate.predict(reloaded, test_dl)
    np.testing.assert_array_equal(pred_disk, pred_mem)
    np.testing.assert_array_equal(anchors_disk, anchors)
    assert pred_mem.shape == (2018, 10, 2) and obs.sum() == 5241
    assert infer_ms > 0


def _row(model, mae):
    m = {"mae_speed": mae, "rmse_speed": 1.0, "mae_accel": 0.1, "rmse_accel": 0.2, "mae_speed_h1": mae,
         "n_windows": 3, "n_obs_steps": 4}
    return evaluate.result_row(model, 0, 0, m, n_params=5)


def test_results_upsert_replaces_same_key(tmp_path):
    csv = tmp_path / "results.csv"
    evaluate.upsert_results([_row("linear", 1.0), _row("persistence", 9.0)], csv)
    evaluate.upsert_results([_row("linear", 2.123456)], csv)

    table = pd.read_csv(csv)
    assert sorted(table["model"]) == ["linear", "persistence"]
    assert table.set_index("model")["mae_speed"].to_dict() == {"linear": 2.1235, "persistence": 9.0}


def test_tagged_runs_keep_separate_checkpoints_log_and_results(processed, tmp_path):
    log, csv = tmp_path / "train_log.csv", tmp_path / "results.csv"
    paths = [train.train("linear", seed=0, test_fold=0, tag=tag, epochs=1, processed=processed, out=tmp_path,
                         train_log=log, log=lambda _: None)[0] for tag in ("a", "b", "b")]
    evaluate.upsert_results([evaluate.evaluate_checkpoint(p, processed) for p in paths], csv)

    assert [p.name for p in paths] == ["linear-a_f0_s0.pt", "linear-b_f0_s0.pt", "linear-b_f0_s0.pt"]
    assert pd.read_csv(log)["run"].tolist() == ["linear-a", "linear-b"]
    results = pd.read_csv(csv)
    assert results["run"].tolist() == ["linear-a", "linear-b"]
    assert set(results["model"]) == {"linear"}
    with pytest.raises(ValueError, match="tag"):
        train.run_name("linear", "h 64")


def test_hp_pairs_parse_to_typed_values():
    assert train.parse_hp(["hidden=64", "dropout=0.1", "cell=gru", "bidirectional=true", "kernels=[3,5]"]) == {
        "hidden": 64, "dropout": 0.1, "cell": "gru", "bidirectional": True, "kernels": [3, 5]}
    with pytest.raises(ValueError, match="key=value"):
        train.parse_hp(["hidden"])


def test_summary_pools_folds_by_observed_steps():
    def row(run, fold, mae, rmse, n):
        m = {"mae_speed": mae, "rmse_speed": rmse, "mae_accel": 0.1, "rmse_accel": 0.2, "n_windows": 1,
             "n_obs_steps": n}
        return evaluate.result_row(run, 0, fold, m, n_params=7)

    table = pd.DataFrame([row("linear", 0, 4.0, 5.0, 100), row("linear", 1, 6.0, 8.0, 300),
                          row("mlp", 0, 3.0, 4.0, 100), row("mlp", 1, 7.0, 9.0, 300)])
    out = evaluate.summarise(table).set_index("run")

    assert out.loc["linear", "mae_speed"] == pytest.approx(5.5)
    assert out.loc["mlp", "mae_speed"] == pytest.approx(6.0)
    assert out.loc["mlp", "rmse_speed"] == pytest.approx(math.sqrt((16 * 100 + 81 * 300) / 400), abs=1e-4)
    assert out.loc["mlp", "better_than_linear"] == "1/2"
    assert out.loc["mlp", "folds"] == 2


def test_overfit_batch_memorises_linear(processed):
    losses = train.overfit_batch("linear", processed=processed, log=lambda _: None)

    assert len(losses) == 300
    assert losses[-1] < 0.1 * losses[0]


def test_each_model_has_its_own_file():
    # Members work in parallel; two models in one file means two people editing it.
    files = [path.split(":")[0] for path in models.REGISTRY.values()]
    assert len(files) == len(set(files))


def test_missing_member_file_is_named(monkeypatch):
    # A name whose file can never exist, so the test stays valid after members add their models.
    monkeypatch.setitem(models.REGISTRY, "ghost", "models.ghost:Ghost")

    with pytest.raises(ModuleNotFoundError, match="models/ghost.py"):
        models.build("ghost", 8, 60, 10, 2)
