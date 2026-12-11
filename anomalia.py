"""Detetor Neural Próprio da Equipa — deteção de anomalias de condução por veículo (V1, V2).

Modelo: autoencoder denso (PyTorch) sobre janelas de 30 s de telemetria. Cada segundo tem 9 atributos:
  velocidade, aceleração, regime de via (urbano / nacional / autoestrada, one-hot), desvio face à velocidade
  habitual do veículo naquele troço de 200 m (+ máscara de disponibilidade), erro médio absoluto dos 6 modelos
  de previsão (1D-CNN, Transformer, GRU, LSTM, Linear, MLP) e dispersão entre esses modelos.

Um autoencoder por veículo aprende a distribuição habitual de condução desse veículo (que pode ter mais de um
condutor: o modelo não assume um condutor fixo, aprende tudo o que é "normal" no veículo). O erro de reconstrução
mede quão invulgar é cada instante. Para não avaliar uma viagem com um modelo que a viu no treino, os scores são
calculados fora da amostra (k-fold por viagem dentro de cada veículo); o modelo final (todas as viagens) é guardado
em results/anomalia/ para reutilização.

Calibração (por veículo, robusta): z = (log erro − mediana) / (1,4826·MAD).
  Score 0–100 % = clip(z / 4, 0, 1) · 100   →  Normal < 50 % (z < 2) · Atenção 50–75 % · Anomalia ≥ 75 % (z ≥ 3).
  O mesmo mapeamento é usado por instante e por viagem (percentil 90 do log-erro da viagem vs. as restantes
  viagens do veículo: capta desvios fortes mesmo que localizados num troço).

Uso: from anomalia import detect, episodes
"""
import hashlib
import json
import os
import warnings

import numpy as np

CACHE_DIR = "results/anomalia"
FEATURES = ["velocidade", "aceleracao", "urbano", "nacional", "autoestrada",
            "desvio_habitual", "habitual_disponivel", "erro_modelos", "dispersao_modelos"]
# Grupos legíveis para explicar "o que está fora do normal" em cada instante.
GROUPS = [("Velocidade", [0]), ("Aceleração / travagem", [1]), ("Tipo de via", [2, 3, 4]),
          ("Desvio do habitual no troço", [5, 6]), ("Erro dos 6 modelos", [7, 8])]
SEVERITIES = ["Normal", "Atenção", "Anomalia"]
CONFIG = {"window_s": 30, "stride_train": 3, "k_folds": 5, "epochs": 40, "batch": 256, "lr": 1e-3,
          "hidden": [128, 32], "latent": 12, "smooth_s": 5, "z_max": 4.0, "z_att": 2.0, "z_anom": 3.0, "seed": 7,
          "trip_stat": "p90_log_err", "version": 1}


def _regime_onehot(v):
    return np.stack([v < 50, (v >= 50) & (v <= 90), v > 90], axis=1).astype(np.float32)


def build_features(df, model_cols):
    """Matriz (n, 9) na ordem das linhas de df (que deve vir ordenado por viagem e tempo)."""
    v = df["speed_kmh"].to_numpy(float)
    acc = np.nan_to_num(df["accel_ms2"].to_numpy(float))
    hab = df["hab_speed"].to_numpy(float)
    dev = np.where(np.isfinite(hab), v - hab, 0.0)
    hab_ok = np.isfinite(hab).astype(float)
    preds = df[model_cols].to_numpy(float)
    resid = np.abs(v[:, None] - preds)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        ens = np.nanmean(resid, axis=1)
        spread = np.nanmax(preds, axis=1) - np.nanmin(preds, axis=1)
    ens, spread = np.nan_to_num(ens), np.nan_to_num(spread)
    return np.column_stack([v, acc, _regime_onehot(v), dev, hab_ok, ens, spread]).astype(np.float32)


def _windows(n, w, stride):
    if n < w:
        return np.zeros(0, int)
    starts = list(range(0, n - w + 1, stride))
    if starts[-1] != n - w:
        starts.append(n - w)
    return np.asarray(starts)


def _make_model(torch, d_in):
    nn = torch.nn
    h1, h2 = CONFIG["hidden"]
    lat = CONFIG["latent"]
    return nn.Sequential(nn.Linear(d_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, lat), nn.ReLU(),
                         nn.Linear(lat, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, d_in))


def _stack(Xn, segs, stride):
    w = CONFIG["window_s"]
    out = [Xn[a + s:a + s + w].reshape(-1) for a, b in segs for s in _windows(b - a, w, stride)]
    return np.stack(out) if out else np.zeros((0, w * Xn.shape[1]), np.float32)


def _train(torch, Xn, segs):
    torch.manual_seed(CONFIG["seed"])
    W = torch.from_numpy(_stack(Xn, segs, CONFIG["stride_train"]))
    model = _make_model(torch, W.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    g = torch.Generator().manual_seed(CONFIG["seed"])
    losses = []
    for _ in range(CONFIG["epochs"]):
        perm = torch.randperm(len(W), generator=g)
        tot = 0.0
        for k in range(0, len(W), CONFIG["batch"]):
            xb = W[perm[k:k + CONFIG["batch"]]]
            loss = ((model(xb) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        losses.append(tot / len(W))
    model.eval()
    return model, losses, len(W)


def _score_trip(torch, model, Xn_trip):
    """Erro quadrático por segundo e por atributo, média das janelas (stride 1) que cobrem cada segundo."""
    w, n, f = CONFIG["window_s"], len(Xn_trip), Xn_trip.shape[1]
    starts = _windows(n, w, 1)
    with torch.no_grad():
        Wt = torch.from_numpy(np.stack([Xn_trip[s:s + w].reshape(-1) for s in starts]))
        err = ((model(Wt) - Wt) ** 2).numpy().reshape(len(starts), w, f)
    acc = np.zeros((n, f))
    cnt = np.zeros(n)
    for j, s in enumerate(starts):
        acc[s:s + w] += err[j]
        cnt[s:s + w] += 1
    return acc / np.maximum(cnt, 1)[:, None]


def _fingerprint(X, trips, vehicles):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X).tobytes())
    h.update("|".join(map(str, trips)).encode())
    h.update("|".join(map(str, vehicles)).encode())
    h.update(json.dumps(CONFIG, sort_keys=True).encode())
    return h.hexdigest()[:16]


def _robust(a):
    a = np.asarray(a, float)
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med))) * 1.4826
    return med, max(mad, 1e-6)


def to_score(z):
    return np.clip(np.asarray(z, float) / CONFIG["z_max"], 0, 1) * 100


def to_sev(z):
    z = np.asarray(z, float)
    return np.where(z >= CONFIG["z_anom"], 2, np.where(z >= CONFIG["z_att"], 1, 0))


def detect(df, model_cols, cache_dir=CACHE_DIR, retrain=False, log=print):
    """Devolve (colunas por linha de df, resumo por viagem, metadados do detetor).

    df tem de estar ordenado por trip_id e t_utc e conter vehicle, speed_kmh, accel_ms2, hab_speed e model_cols.
    """
    trips = df["trip_id"].to_numpy()
    vehs = df["vehicle"].astype(str).to_numpy()
    X = build_features(df, model_cols)
    fp = _fingerprint(X, trips, vehs)
    os.makedirs(cache_dir, exist_ok=True)
    cache_npz = os.path.join(cache_dir, "scores_oof.npz")
    meta_json = os.path.join(cache_dir, "detetor_meta.json")

    if not retrain and os.path.exists(cache_npz) and os.path.exists(meta_json):
        with open(meta_json, encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("fingerprint") == fp:
            d = np.load(cache_npz)
            log(f"  detetor neural: resultados em cache ({cache_dir}, fingerprint {fp})")
            return _summarize(df, d["err"], d["grp"], meta)

    import torch
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    n, f = X.shape
    err_sec = np.full(n, np.nan)
    grp_sec = np.zeros((n, len(GROUPS)))
    meta = {"fingerprint": fp, "config": CONFIG, "features": FEATURES, "groups": [g for g, _ in GROUPS],
            "vehicles": {}, "architecture": None}
    bounds = {}  # índices contíguos [a, b) por viagem
    for i, t in enumerate(trips):
        a, _ = bounds.get(t, (i, i))
        bounds[t] = (a, i + 1)

    for veh in sorted(set(vehs)):
        vt = sorted({t for t, v in zip(trips, vehs) if v == veh})
        folds = [vt[k::CONFIG["k_folds"]] for k in range(CONFIG["k_folds"])]
        fold_losses = []
        for k, test in enumerate(folds):
            train_t = [t for t in vt if t not in test]
            rows = np.concatenate([np.arange(*bounds[t]) for t in train_t])
            mu, sd = X[rows].mean(0), np.maximum(X[rows].std(0), 1e-3)
            Xn = ((X - mu) / sd).astype(np.float32)
            model, losses, nw = _train(torch, Xn, [bounds[t] for t in train_t])
            fold_losses.append(losses[-1])
            for t in test:
                a, b = bounds[t]
                e = _score_trip(torch, model, Xn[a:b])
                err_sec[a:b] = e.mean(1)
                grp_sec[a:b] = np.stack([e[:, idx].sum(1) for _, idx in GROUPS], 1)
            log(f"  detetor neural {veh}: fold {k + 1}/{len(folds)} — {len(train_t)} viagens de treino, "
                f"{nw} janelas, perda final {losses[-1]:.4f}")
        # Modelo final do veículo (todas as viagens) — guardado para reutilização.
        rows = np.concatenate([np.arange(*bounds[t]) for t in vt])
        mu, sd = X[rows].mean(0), np.maximum(X[rows].std(0), 1e-3)
        Xn = ((X - mu) / sd).astype(np.float32)
        model, losses, nw = _train(torch, Xn, [bounds[t] for t in vt])
        n_params = int(sum(p.numel() for p in model.parameters()))
        torch.save({"state_dict": model.state_dict(), "mean": mu, "std": sd, "config": CONFIG, "features": FEATURES},
                   os.path.join(cache_dir, f"detetor_{veh}.pt"))
        meta["vehicles"][veh] = {"trips": len(vt), "windows_final": nw, "loss_final": round(losses[-1], 5),
                                 "loss_oof_folds": [round(x, 5) for x in fold_losses], "params": n_params,
                                 "loss_curve": [round(x, 5) for x in losses]}
        d_in = CONFIG["window_s"] * f
        h1, h2 = CONFIG["hidden"]
        meta["architecture"] = f"Autoencoder denso {d_in}→{h1}→{h2}→{CONFIG['latent']}→{h2}→{h1}→{d_in} (ReLU)"
        log(f"  detetor neural {veh}: modelo final guardado ({n_params} parâmetros)")

    np.savez_compressed(cache_npz, err=err_sec, grp=grp_sec)
    with open(meta_json, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    return _summarize(df, err_sec, grp_sec, meta)


def _summarize(df, err_sec, grp_sec, meta):
    trips = df["trip_id"].to_numpy()
    vehs = df["vehicle"].astype(str).to_numpy()
    s = CONFIG["smooth_s"]
    order = {}
    for i, t in enumerate(trips):
        order.setdefault(t, []).append(i)
    # Suavização por viagem (média móvel centrada de 5 s) para evitar cintilação instante a instante.
    sm = np.zeros(len(df))
    for t, idx in order.items():
        e = np.asarray(err_sec[idx], float)
        pad = np.pad(e, (s // 2, s - 1 - s // 2), mode="edge")
        sm[idx] = np.convolve(pad, np.ones(s) / s, mode="valid")
    le = np.log(sm + 1e-6)
    out_z = np.zeros(len(df))
    calib, trip_sum = {}, {}
    for veh in sorted(set(vehs)):
        m = vehs == veh
        med, mad = _robust(le[m])
        out_z[m] = (le[m] - med) / mad
        tmeans = {t: float(np.percentile(le[order[t]], 90)) for t in sorted(set(trips[m]))}
        tmed, tmad = _robust(list(tmeans.values()))
        calib[veh] = {"inst_median": round(med, 4), "inst_mad": round(mad, 4),
                      "trip_median": round(tmed, 4), "trip_mad": round(tmad, 4)}
        for t, v in tmeans.items():
            zt = (v - tmed) / tmad
            zi = out_z[order[t]]
            sev_i = to_sev(zi)
            trip_sum[t] = {"z": round(float(zt), 2), "score": int(round(float(to_score(zt)))),
                           "sev": SEVERITIES[int(to_sev(zt))],
                           "share": {SEVERITIES[k]: round(float((sev_i == k).mean() * 100), 1) for k in range(3)},
                           "peak": int(round(float(to_score(zi.max()))))}
    meta = {**meta, "calibration": calib}
    cols = {"an_score": np.round(to_score(out_z)).astype(int), "an_z": out_z,
            "an_group": np.argmax(grp_sec, axis=1)}
    return cols, trip_sum, meta


def episodes(score, group, min_len=5, gap=5, top=5):
    """Episódios contíguos com severidade Anomalia (score ≥ 75 %), fundindo lacunas de até `gap` s."""
    thr = CONFIG["z_anom"] / CONFIG["z_max"] * 100
    on = np.asarray(score) >= thr
    group = np.asarray(group)
    idx = np.flatnonzero(on)
    if not len(idx):
        return []
    segs, a, prev = [], idx[0], idx[0]
    for k in idx[1:]:
        if k - prev > gap:
            segs.append((a, prev))
            a = k
        prev = k
    segs.append((a, prev))
    out = []
    for a, b in segs:
        if b - a + 1 < min_len:
            continue
        seg = np.asarray(score[a:b + 1])
        k = a + int(seg.argmax())
        g = int(np.bincount(group[a:b + 1], minlength=len(GROUPS)).argmax())
        out.append({"i0": int(a), "i1": int(b), "ipeak": int(k), "peak": int(seg.max()), "group": g})
    return sorted(out, key=lambda e: (-e["peak"], -(e["i1"] - e["i0"])))[:top]
