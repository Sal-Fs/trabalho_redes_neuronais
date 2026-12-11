"""Gera figuras/dashboardRN.html (ou o caminho dado como argumento) — radar de telemetria estilo Flightradar24 (versão executiva).

- Velocidade real + os 6 modelos aprendidos (1D-CNN, Transformer, GRU, LSTM, Linear, MLP), lidos de
  results/steps/<run>_f<k>_s0.parquet (apenas runs com os 7 folds; baselines excluídas).
- Osciloscópio interativo (tooltips, legenda, zoom/pan, janela temporal) com exportação PNG.
- Co-piloto contextual determinístico (regras estatísticas, 100% offline).
- Analytics & Rankings: (1) MAE/RMSE por regime de via, (2) perfil de velocidade por veículo e viagem,
  (3) veredito da corrida atual. Métricas calculadas sobre os passos observados (obs == 1) dos 7 folds.
- Perfil habitual de cada veículo (V1, V2) por regime de via e por troço, a partir das restantes viagens desse
  veículo (média, mediana, desvio, percentis; sem assumir um condutor fixo) e estilo de cada viagem.
- Monitor de Anomalias: Detetor Neural Próprio da Equipa (anomalia.py — autoencoder PyTorch por veículo, scores
  fora da amostra, pesos em results/anomalia/) com score 0–100 % e severidade por instante e por viagem.
- Avaliação Contextual Externa (contexto_externo.py), pré-calculada aqui e embutida no HTML só para as viagens com
  alerta: meteorologia Open-Meteo Archive, registos de via/buracos e parecer. Com ANTHROPIC_API_KEY no .env (ou no
  ambiente) e internet, o parecer vem do serviço externo; sem chave, de um gerador contextual local. O HTML não
  contém chaves nem faz pedidos a APIs de IA.

Mapa: apenas camadas sem API key (OpenStreetMap e Esri World Imagery).

Uso: python gerar_dashboard.py [saida.html] [--retrain]   (por defeito: figuras/dashboardRN.html;
     --retrain força o re-treino do detetor neural)
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

import anomalia
import contexto_externo

STEPS_DIR = "results/steps"
SERIES = "data/processed/v1/series.parquet"
RESULTS = "results/results.csv"
# Caminhos relativos à pasta do script, para correr a partir de qualquer diretório.
_POS_ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
_ARG_OUT = os.path.abspath(_POS_ARGS[0]) if _POS_ARGS else None  # relativo ao diretório de quem chama
os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT = _ARG_OUT or "figuras/dashboardRN.html"
K_FOLDS = 7

# Famílias de modelos aprendidos: (prefixo do run, nome apresentado, cor fixa da paleta validada no fundo escuro).
FAMILIES = [
    ("cnn", "1D-CNN", "#00a888"),
    ("transformer", "Transformer", "#d28e05"),
    ("gru", "GRU", "#338ced"),
    ("lstm", "LSTM", "#e76624"),
    ("linear", "Linear", "#9887ef"),
    ("mlp", "MLP", "#e24d8b"),
]
BASELINES = {"persistence", "constant_accel"}

# Regimes de via pela velocidade real: Urbano < 50, Nacional/Periurbano 50–90, Autoestrada > 90 km/h.
REGIMES = [("urb", "Urbano", "< 50 km/h"), ("nac", "Nacional / Periurbano", "50–90 km/h"),
           ("ae", "Autoestrada", "> 90 km/h")]


def regime_of(v):
    v = np.asarray(v, dtype=float)
    return np.where(v < 50, "urb", np.where(v <= 90, "nac", "ae"))


def family_of(run):
    for prefix, label, color in FAMILIES:
        if run == prefix or run.startswith(prefix + "-"):
            return prefix, label, color
    return None


def discover_runs():
    """Runs de modelos aprendidos com ficheiros de steps nos 7 folds."""
    folds = defaultdict(set)
    for f in glob.glob(os.path.join(STEPS_DIR, "*_f*_s0.parquet")):
        m = re.fullmatch(r"(.+)_f(\d+)_s0\.parquet", os.path.basename(f))
        if m:
            folds[m.group(1)].add(int(m.group(2)))
    keep, skipped = [], []
    for run, fs in sorted(folds.items()):
        if run in BASELINES or family_of(run) is None:
            continue
        (keep if fs >= set(range(K_FOLDS)) else skipped).append((run, sorted(fs)))
    return [r for r, _ in keep], skipped


def err_stats(resid):
    r = np.asarray(resid, dtype=float)
    if len(r) == 0:
        return None
    return {"mae": round(float(np.abs(r).mean()), 3), "rmse": round(float(np.sqrt((r ** 2).mean())), 3),
            "n": int(len(r))}


print("A procurar modelos aprendidos em results/steps/ ...")
runs, skipped = discover_runs()
for r, fs in skipped:
    print(f"  ! {r}: só folds {fs} — ignorado (faltam folds)")
# Um run por família (o primeiro encontrado), para manter os nomes limpos.
by_family = {}
for r in runs:
    by_family.setdefault(family_of(r)[0], r)
if not by_family:
    raise SystemExit("Nenhum modelo aprendido com os 7 folds em results/steps/.")

print("A carregar telemetria ...")
series = pd.read_parquet(SERIES).sort_values(["trip_id", "t_utc"]).reset_index(drop=True)

# ---------- Previsões por segundo + métricas (obs == 1) globais, por regime e por viagem ----------
per_sec, obs_rows = {}, []
for fam, run in by_family.items():
    steps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{STEPS_DIR}/{run}_f*_s0.parquet"))],
                      ignore_index=True)
    # Previsão mostrada em cada segundo = média dos horizontes h1..h10 que cobrem esse segundo.
    per_sec[run] = (steps.groupby(["trip_id", "t_utc"], as_index=False)["pred_speed_kmh"].mean()
                    .rename(columns={"pred_speed_kmh": run}))
    o = steps.loc[steps["obs"] == 1, ["trip_id", "true_speed_kmh", "resid_speed_kmh"]].copy()
    o["run"] = run
    obs_rows.append(o)
obs = pd.concat(obs_rows, ignore_index=True)
obs["regime"] = regime_of(obs["true_speed_kmh"])

model_stats = {}
for run, g in obs.groupby("run"):
    st = {"all": err_stats(g["resid_speed_kmh"])}
    for key, *_ in REGIMES:
        st[key] = err_stats(g.loc[g["regime"] == key, "resid_speed_kmh"])
    model_stats[run] = st

trip_metrics = defaultdict(dict)
for (tid, run), g in obs.groupby(["trip_id", "run"]):
    st = err_stats(g["resid_speed_kmh"])
    for key, *_ in REGIMES:
        sub = g.loc[g["regime"] == key, "resid_speed_kmh"]
        st[key] = err_stats(sub)["mae"] if len(sub) >= 20 else None  # só com amostra mínima
    trip_metrics[tid][run] = st

regime_steps = {key: int((obs.loc[obs["run"] == next(iter(by_family.values())), "regime"] == key).sum())
                for key, *_ in REGIMES}

# Valores da equipa em results.csv (referência), ponderados por passos observados como no evaluate.py.
res = pd.read_csv(RESULTS)
team_mae = {}
for run, g in res.groupby("run"):
    if run in per_sec and g["test_fold"].nunique() >= K_FOLDS:
        w = g["n_obs_steps"].to_numpy(float)
        team_mae[run] = round(float((g["mae_speed"] * w).sum() / w.sum()), 3)

ordered = sorted(per_sec, key=lambda r: model_stats[r]["all"]["mae"])
MODELS = []
for run in ordered:
    fam, label, color = family_of(run)
    MODELS.append({"run": run, "label": label, "color": color, "family": fam,
                   "stats": model_stats[run], "team_mae": team_mae.get(run)})
print("  modelos (por MAE global):", ", ".join(f"{m['label']} {m['stats']['all']['mae']:.3f}" for m in MODELS))

df = series
for run, sec in per_sec.items():
    df = df.merge(sec, on=["trip_id", "t_utc"], how="left")

# ---------- Histórico habitual do veículo por célula de 200 m (leave-one-trip-out) ----------
g_vct = df.groupby(["vehicle", "cell_id", "trip_id"])["speed_kmh"].agg(["sum", "count"]).reset_index()
g_vc = g_vct.groupby(["vehicle", "cell_id"]).agg(s=("sum", "sum"), c=("count", "sum"),
                                                 ntrips=("trip_id", "nunique")).reset_index()
hab = g_vct.merge(g_vc, on=["vehicle", "cell_id"])
hab["hab_speed"] = (hab["s"] - hab["sum"]) / (hab["c"] - hab["count"]).replace(0, np.nan)
hab["hab_trips"] = hab["ntrips"] - 1
hab.loc[hab["hab_trips"] < 2, "hab_speed"] = np.nan  # >= 2 outras viagens para ser "habitual"
df = df.merge(hab[["vehicle", "cell_id", "trip_id", "hab_speed", "hab_trips"]],
              on=["vehicle", "cell_id", "trip_id"], how="left")

# ---------- Detetor Neural Próprio da Equipa (autoencoder por veículo, scores fora da amostra) ----------
print("A treinar/carregar o detetor neural de anomalias ...")
df = df.sort_values(["trip_id", "t_utc"]).reset_index(drop=True)
_an_cols, AN_TRIPS, AN_META = anomalia.detect(df, [m["run"] for m in MODELS], retrain="--retrain" in sys.argv)
for _c, _v in _an_cols.items():
    df[_c] = _v


def speed_profile(v):
    v = np.asarray(v, dtype=float)
    reg = regime_of(v)
    moving = v[v > 5]
    return {"mean": round(float(v.mean()), 1), "mean_moving": round(float(moving.mean()), 1) if len(moving) else 0.0,
            "max": round(float(v.max()), 1), "p90": round(float(np.percentile(v, 90)), 1),
            "pct": {k: round(float((reg == k).mean() * 100), 1) for k, *_ in REGIMES}}


# ---------- Perfil de condução por veículo ----------
vehicles = {}
for v, g in df.groupby("vehicle"):
    mv = g.loc[g["speed_kmh"] > 10, "speed_kmh"]
    vehicles[v] = {**speed_profile(g["speed_kmh"]), "trips": int(g["trip_id"].nunique()),
                   "hours": round(len(g) / 3600, 1),
                   "p50": round(float(mv.median()), 1), "p85": round(float(mv.quantile(0.85)), 1)}


# ---------- Camada investigativa: padrões por veículo (multi-condutor) e anomalias por viagem ----------
# Cada viagem é comparada com as RESTANTES viagens do mesmo veículo (leave-one-trip-out), por regime de via,
# por troço (células de 200 m, via hab_speed) e pela taxa de travagens fortes. O perfil guarda média, mediana,
# dispersão e percentis — não assume um condutor fixo; o "estilo" de cada viagem fica registado à parte.
INV_MOVING_KMH = 5.0     # amostras com o carro em movimento
INV_MIN_REG_S = 60       # segundos mínimos de um regime numa viagem para entrar no perfil
INV_MIN_REF = 3          # viagens de referência mínimas para emitir um alerta
HARSH_BRAKE = -1.5       # m/s² — travagem forte (≈ percentil 0,3 de toda a frota)
INV_Z, INV_Z_HIGH = 1.5, 2.5


def _r(x, nd=1):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def _dist(vals, floor):
    """Resumo robusto de uma distribuição de valores por viagem."""
    a = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if len(a) == 0:
        return None
    return {"n": int(len(a)), "mean": _r(a.mean()), "median": _r(np.median(a)),
            "std": _r(max(a.std(ddof=1) if len(a) > 1 else 0.0, floor)),
            "p10": _r(np.percentile(a, 10)), "p25": _r(np.percentile(a, 25)),
            "p75": _r(np.percentile(a, 75)), "p90": _r(np.percentile(a, 90)),
            "min": _r(a.min()), "max": _r(a.max())}


def _harsh_events(acc):
    """Número de travagens fortes (inícios de episódios com aceleração <= HARSH_BRAKE)."""
    b = np.asarray(acc, dtype=float) <= HARSH_BRAKE
    return int(b[0] + (b[1:] & ~b[:-1]).sum()) if len(b) else 0


mv_df = df.loc[df["speed_kmh"] > INV_MOVING_KMH,
               ["vehicle", "trip_id", "t_utc", "speed_kmh", "accel_ms2", "hab_speed", "lat", "lon"]].copy()
mv_df["regime"] = regime_of(mv_df["speed_kmh"])
mv_df["dev"] = mv_df["speed_kmh"] - mv_df["hab_speed"]

trip_feat = {}
for tid, g in mv_df.groupby("trip_id"):
    regs = {}
    for key, *_ in REGIMES:
        s = g.loc[g["regime"] == key, "speed_kmh"]
        regs[key] = {"mean": float(s.mean()), "n": int(len(s)),
                     "p85": float(s.quantile(0.85))} if len(s) >= INV_MIN_REG_S else None
    hours = len(g) / 3600
    d = g["dev"].dropna()
    trip_feat[tid] = {"vehicle": str(g["vehicle"].iloc[0]), "regimes": regs,
                      "brake_n": _harsh_events(g["accel_ms2"].fillna(0)),
                      "brake": _harsh_events(g["accel_ms2"].fillna(0)) / hours if hours >= 0.05 else None,
                      "acc_sd": float(g["accel_ms2"].std()),
                      "celldev": float(d.mean()) if len(d) >= 60 else None, "celln": int(len(d))}

inv_vehicles, inv_trips = {}, {}
for veh in sorted({f["vehicle"] for f in trip_feat.values()}):
    vt = [t for t, f in trip_feat.items() if f["vehicle"] == veh]
    gv = mv_df.loc[mv_df["vehicle"] == veh]
    prof = {"trips": len(vt), "regimes": {}}
    for key, *_ in REGIMES:
        means = [trip_feat[t]["regimes"][key]["mean"] for t in vt if trip_feat[t]["regimes"][key]]
        dist = _dist(means, 3.0)
        s = gv.loc[gv["regime"] == key, "speed_kmh"]
        if dist and len(s):
            dist.update({"s_p15": _r(s.quantile(.15)), "s_p50": _r(s.median()), "s_p85": _r(s.quantile(.85)),
                         "hours": _r(len(s) / 3600, 2)})
        prof["regimes"][key] = dist
    prof["brake"] = _dist([trip_feat[t]["brake"] for t in vt], 0.5)
    prof["celldev"] = _dist([trip_feat[t]["celldev"] for t in vt], 3.0)
    inv_vehicles[veh] = prof

    for tid in vt:
        f, others = trip_feat[tid], [t for t in vt if t != tid]
        alerts, zs, out_regs = [], [], {}

        def compare(x, ref_vals, floor):
            ref = _dist(ref_vals, floor)
            if x is None or ref is None or ref["n"] < INV_MIN_REF:
                return ref, None, None
            return ref, (x - ref["median"]) / ref["std"], x - ref["median"]

        for key, lab, _rng in REGIMES:
            cur = f["regimes"][key]
            ref, z, delta = compare(cur["mean"] if cur else None,
                                    [trip_feat[t]["regimes"][key]["mean"] for t in others
                                     if trip_feat[t]["regimes"][key]], 3.0)
            out_regs[key] = {"mean": _r(cur["mean"]) if cur else None, "n": cur["n"] if cur else 0,
                             "z": _r(z, 2), "delta": _r(delta), "ref": ref}
            if z is not None:
                zs.append((z, cur["n"]))
                if abs(z) >= INV_Z and abs(delta) >= 5:
                    alerts.append({"kind": "regime", "regime": key, "dir": "down" if z < 0 else "up",
                                   "sev": "alta" if abs(z) >= INV_Z_HIGH or abs(delta) >= 12 else "média",
                                   "z": _r(z, 2), "value": _r(cur["mean"]), "ref_median": ref["median"],
                                   "ref_p10": ref["p10"], "ref_p90": ref["p90"], "ref_n": ref["n"],
                                   "text": f"Em {lab.lower()}, a média desta viagem foi {cur['mean']:.0f} km/h; "
                                           f"o habitual do veículo {veh} é ~{ref['median']:.0f} km/h "
                                           f"(p10–p90 {ref['p10']:.0f}–{ref['p90']:.0f}, {ref['n']} viagens) "
                                           f"→ {abs(delta):.0f} km/h {'abaixo' if z < 0 else 'acima'} do padrão."})
        ref_b, zb, db = compare(f["brake"], [trip_feat[t]["brake"] for t in others], 0.5)
        # Só com >= 3 travagens fortes e acima do p90 do veículo (evita alarmes por 1 evento em viagens curtas).
        if zb is not None and zb >= INV_Z and f["brake_n"] >= 3 and f["brake"] > ref_b["p90"]:
            alerts.append({"kind": "brake", "dir": "up", "sev": "alta" if zb >= INV_Z_HIGH else "média",
                           "z": _r(zb, 2), "value": _r(f["brake"]), "ref_median": ref_b["median"],
                           "ref_p10": ref_b["p10"], "ref_p90": ref_b["p90"], "ref_n": ref_b["n"],
                           "text": f"Travagens fortes (≤ {HARSH_BRAKE} m/s²): {f['brake_n']} episódios, "
                                   f"{f['brake']:.1f} por hora em movimento, "
                                   f"contra ~{ref_b['median']:.1f}/h habituais no veículo {veh} "
                                   f"(p90 {ref_b['p90']:.1f}/h)."})
        ref_c, zc, dc = compare(f["celldev"], [trip_feat[t]["celldev"] for t in others], 3.0)
        if zc is not None and abs(zc) >= INV_Z and abs(f["celldev"]) >= 5:
            alerts.append({"kind": "cells", "dir": "down" if f["celldev"] < 0 else "up",
                           "sev": "alta" if abs(zc) >= INV_Z_HIGH else "média", "z": _r(zc, 2),
                           "value": _r(f["celldev"]), "ref_median": ref_c["median"], "ref_p10": ref_c["p10"],
                           "ref_p90": ref_c["p90"], "ref_n": ref_c["n"],
                           "text": f"Nos mesmos troços de 200 m, esta viagem andou em média {abs(f['celldev']):.0f} km/h "
                                   f"{'mais devagar' if f['celldev'] < 0 else 'mais depressa'} do que o habitual "
                                   f"do veículo nesses troços ({f['celln']} s comparáveis)."})

        # Índice de estilo: desvio médio (ponderado pelo tempo) face ao padrão do veículo nos vários regimes.
        style_idx = sum(z * n for z, n in zs) / sum(n for _, n in zs) if zs else None
        style = (None if style_idx is None else "contido" if style_idx <= -0.75
                 else "rápido" if style_idx >= 0.75 else "habitual")

        # Ponto focal: onde o desvio face ao troço habitual é mais forte (janela de 60 s); senão, meio da viagem.
        g = mv_df.loc[mv_df["trip_id"] == tid].reset_index(drop=True)
        main = max(alerts, key=lambda a: abs(a["z"])) if alerts else None
        roll = g["dev"].rolling(60, min_periods=30).mean()
        if main and main["dir"] in ("down", "up") and roll.notna().any():
            k = int(roll.idxmin() if main["dir"] == "down" else roll.idxmax())
        else:
            k = len(g) // 2
        all_t = df.loc[df["trip_id"] == tid, "t_utc"]
        inv_trips[tid] = {
            "t0": all_t.min().strftime("%Y-%m-%dT%H:%M:%SZ"), "t1": all_t.max().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "style": style, "style_idx": _r(style_idx, 2), "regimes": out_regs,
            "brake": _r(f["brake"]), "brake_n": f["brake_n"], "brake_z": _r(zb, 2), "acc_sd": _r(f["acc_sd"], 3),
            "celldev": _r(f["celldev"]), "celldev_z": _r(zc, 2),
            "alerts": sorted(alerts, key=lambda a: -abs(a["z"])),
            "focus": {"lat": _r(g.loc[k, "lat"], 5), "lon": _r(g.loc[k, "lon"], 5),
                      "t": g.loc[k, "t_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"), "regime": str(g.loc[k, "regime"]),
                      "dev60": _r(roll.iloc[k]) if roll.notna().any() else None},
        }

    # Variações de estilo dentro do mesmo veículo (indício de mais de um condutor ou de dias diferentes).
    styles = [inv_trips[t]["style"] for t in vt if inv_trips[t]["style"]]
    cnt = {s: styles.count(s) for s in ("contido", "habitual", "rápido")}
    prof["styles"] = cnt
    prof["style_trips"] = {s: [t for t in vt if inv_trips[t]["style"] == s] for s in ("contido", "rápido")}
    prof["multi_hint"] = (cnt["contido"] >= 2 and cnt["rápido"] >= 2)
    prof["anomalous_trips"] = sorted(t for t in vt if inv_trips[t]["alerts"])

n_alert_trips = sum(1 for t in inv_trips.values() if t["alerts"])
print(f"  investigação: {len(inv_trips)} viagens comparadas com o padrão do veículo, {n_alert_trips} com alertas")
INV = {"vehicles": inv_vehicles, "trips": inv_trips,
       "params": {"moving_kmh": INV_MOVING_KMH, "min_regime_s": INV_MIN_REG_S, "min_ref": INV_MIN_REF,
                  "harsh_brake": HARSH_BRAKE, "z": INV_Z, "z_high": INV_Z_HIGH}}


def col(a, nd):
    """Lista JSON compacta: arredonda e troca NaN por null."""
    out = np.round(np.asarray(a, dtype=float), nd).tolist()
    return [None if (x != x) else x for x in out]


trips_data, trip_list = {}, []
for tid, g in df.groupby("trip_id", sort=True):
    g = g.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    if len(g) < 10:
        continue
    prof = speed_profile(g["speed_kmh"])
    dominant = max(prof["pct"], key=prof["pct"].get)
    trips_data[tid] = {
        "lat": col(g["lat"], 6), "lon": col(g["lon"], 6),
        "spd": col(g["speed_kmh"], 1), "acc": col(g["accel_ms2"], 2),
        "yaw": col(g["yaw_rate_dps"], 1), "hd": col(g["heading_deg"].fillna(0), 0),
        "ax": col(g["acc_x_mg"], 0), "ay": col(g["acc_y_mg"], 0), "az": col(g["acc_z_mg"], 0),
        "obs": g["obs"].astype(int).tolist(), "ovs": g["ev_overspeed"].astype(int).tolist(),
        "cell": g["cell_id"].astype(str).tolist(), "utc": g["t_utc"].astype(str).str[11:19].tolist(),
        "hab": col(g["hab_speed"], 1), "habn": g["hab_trips"].fillna(0).astype(int).tolist(),
        "pred": {m["run"]: col(g[m["run"]], 1) for m in MODELS},
        "metrics": trip_metrics.get(tid, {}),
        "an": g["an_score"].astype(int).tolist(), "ag": g["an_group"].astype(int).tolist(),
    }
    AN_TRIPS[tid]["episodes"] = [
        {**e, "t": g.loc[e["ipeak"], "t_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
         "lat": round(float(g.loc[e["ipeak"], "lat"]), 5), "lon": round(float(g.loc[e["ipeak"], "lon"]), 5),
         "spd": round(float(g.loc[e["i0"]:e["i1"], "speed_kmh"].mean()), 1),
         "hab": None if g.loc[e["i0"]:e["i1"], "hab_speed"].isna().all()
         else round(float(g.loc[e["i0"]:e["i1"], "hab_speed"].mean()), 1),
         "regime": str(regime_of([g.loc[e["ipeak"], "speed_kmh"]])[0])}
        for e in anomalia.episodes(g["an_score"].to_numpy(), g["an_group"].to_numpy())]
    trip_list.append({"id": tid, "vehicle": str(g["vehicle"].iloc[0]), "n": len(g), "regime": dominant, **prof})
trip_list.sort(key=lambda t: t["id"])

# ---------- Avaliação Contextual Externa (pré-calculada; só viagens com alerta do detetor neural) ----------
GROUP_NAMES = [g for g, _ in anomalia.GROUPS]
REG_LABEL = {k: lab for k, lab, _ in REGIMES}
ctx_cases = {}
for tid, a in AN_TRIPS.items():
    it = INV["trips"].get(tid)
    if tid not in trips_data or it is None or (a["sev"] == "Normal" and not a.get("episodes")):
        continue
    veh = next(t["vehicle"] for t in trip_list if t["id"] == tid)
    pv = INV["vehicles"][veh]
    ep0 = a["episodes"][0] if a.get("episodes") else None
    ctx_cases[tid] = {
        "_focus": {"lat": ep0["lat"], "lon": ep0["lon"], "t": ep0["t"]} if ep0 else it["focus"],
        "veiculo": veh, "viagem": tid, "inicio_utc": it["t0"], "fim_utc": it["t1"],
        "detetor": {"nome": "Detetor Neural Próprio da Equipa (autoencoder por veículo)",
                    "score_viagem_pct": a["score"], "severidade_viagem": a["sev"], "pico_instante_pct": a["peak"],
                    "percentagem_do_tempo": a["share"],
                    "episodios": [{"pico_score_pct": e["peak"], "duracao_s": e["i1"] - e["i0"] + 1, "hora_utc": e["t"],
                                   "causa_principal": GROUP_NAMES[e["group"]], "tipo_de_via": REG_LABEL[e["regime"]],
                                   "velocidade_media_kmh": e["spd"], "habitual_kmh": e["hab"]} for e in a["episodes"]]},
        "alertas_estatisticos": [{"tipo": al["kind"], "direcao": "abaixo" if al["dir"] == "down" else "acima",
                                  "descricao": al["text"]} for al in it["alerts"]],
        "estilo_viagem": it["style"], "estilos_veiculo": pv["styles"], "multi_condutor": pv["multi_hint"],
        "perfil_veiculo": {REG_LABEL[k]: ({kk: r[kk] for kk in ("median", "p10", "p90", "n")} if r else None)
                           for k, r in pv["regimes"].items()},
    }
print(f"A preparar a avaliação contextual de {len(ctx_cases)} viagens com alerta ...")
CTX = contexto_externo.build(ctx_cases)
for tid, c in CTX.items():
    AN_TRIPS[tid]["context"] = c

AN_PAYLOAD = {
    "meta": {"architecture": AN_META["architecture"], "groups": GROUP_NAMES,
             "window_s": anomalia.CONFIG["window_s"], "k_folds": anomalia.CONFIG["k_folds"],
             "epochs": anomalia.CONFIG["epochs"], "thr_att": 50, "thr_anom": 75,
             "vehicles": {v: {k: m[k] for k in ("trips", "windows_final", "params", "loss_final")}
                          for v, m in AN_META["vehicles"].items()}},
    "trips": AN_TRIPS,
}
INV_UI = {"vehicles": {v: {"regimes": p["regimes"], "styles": p["styles"], "multi_hint": p["multi_hint"],
                           "trips": p["trips"]} for v, p in INV["vehicles"].items()},
          "style": {t: d["style"] for t, d in INV["trips"].items()}}

payload = {"models": MODELS, "trips": trip_list, "vehicles": vehicles, "inv": INV_UI, "an": AN_PAYLOAD,
           "regimes": [{"key": k, "label": lab, "range": rng, "steps": regime_steps[k]} for k, lab, rng in REGIMES]}


def js(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


HTML = r"""<!DOCTYPE html>
<html lang="pt">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Radar de Condução — Previsão de Velocidade</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/hammerjs@2.0.8/hammer.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-zoom@2.0.1/dist/chartjs-plugin-zoom.min.js"></script>
<style>
  :root {
    --bg: #0b1120;
    --surface: #111827;
    --surface-2: #162033;
    --card: #0f172a;
    --border: rgba(148, 163, 184, 0.16);
    --border-strong: rgba(148, 163, 184, 0.28);
    --text: #f8fafc;
    --text-soft: #cbd5e1;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-solid: #0284c7;
    --accent-hover: #0369a1;
    --gold: #eab308;
    --ok: #10b981;
    --warn: #f59e0b;
    --danger: #ef4444;
    --radius-lg: 14px;
    --radius-md: 10px;
    --radius-sm: 8px;
  }

  * {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  }

  body {
    background: var(--bg);
    color: var(--text);
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }

  /* Scrollbars discretas */
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.25); border-radius: 999px; }
  ::-webkit-scrollbar-thumb:hover { background: rgba(148, 163, 184, 0.42); }

  /* ---------- Header limpo (apenas o essencial) ---------- */
  header {
    background: var(--surface);
    padding: 10px 20px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
    min-height: 58px;
    z-index: 10;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 9px;
    font-weight: 700;
    font-size: 15px;
    letter-spacing: -0.01em;
    color: var(--text);
    white-space: nowrap;
  }

  .brand-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 0 4px rgba(56, 189, 248, 0.18);
    flex: none;
  }

  .header-controls {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }

  select, button {
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border-strong);
    padding: 7px 12px;
    border-radius: var(--radius-sm);
    font-size: 13px;
    cursor: pointer;
    transition: background .15s ease, border-color .15s ease, color .15s ease, transform .1s ease;
  }

  select:hover, button:hover {
    background: #1e293b;
    border-color: rgba(148, 163, 184, 0.45);
  }

  select:focus-visible, button:focus-visible, input:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }

  #tripSelect {
    min-width: 240px;
    max-width: 320px;
    font-weight: 500;
  }

  button.btn-primary {
    background: var(--accent-solid);
    border-color: var(--accent-solid);
    color: #fff;
    font-weight: 600;
    min-width: 96px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
  }

  button.btn-primary:hover {
    background: var(--accent-hover);
    border-color: var(--accent-hover);
  }

  button.btn-primary.playing {
    background: #334155;
    border-color: #475569;
  }

  button.btn-primary.playing:hover {
    background: #475569;
  }

  .seg-speed {
    display: inline-flex;
    background: var(--card);
    border: 1px solid var(--border-strong);
    border-radius: var(--radius-sm);
    padding: 2px;
    gap: 2px;
  }

  .speed-opt {
    border: none;
    background: transparent;
    color: var(--muted);
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 600;
    border-radius: 6px;
  }

  .speed-opt:hover {
    background: rgba(148, 163, 184, 0.12);
    color: var(--text);
  }

  .speed-opt.active {
    background: #1e293b;
    color: var(--accent);
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.35);
  }

  .timeline {
    display: flex;
    align-items: center;
    gap: 12px;
    flex: 1;
    min-width: 220px;
  }

  .time-pill {
    font-size: 12.5px;
    font-weight: 600;
    color: var(--text-soft);
    font-variant-numeric: tabular-nums;
    background: var(--card);
    border: 1px solid var(--border);
    padding: 5px 10px;
    border-radius: 999px;
    white-space: nowrap;
  }

  input[type=range] {
    flex: 1;
    accent-color: var(--accent);
    cursor: pointer;
    height: 6px;
  }

  /* ---------- Layout principal ---------- */
  .main {
    display: flex;
    flex: 1;
    overflow: hidden;
    min-height: 0;
  }

  #map {
    flex: 1;
    height: 100%;
    z-index: 1;
  }

  .hud {
    width: clamp(430px, 37vw, 540px);
    background: var(--surface);
    border-left: 1px solid var(--border);
    padding: 16px 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 16px;
    overflow-y: auto;
  }

  /* Barra de navegação do painel lateral */
  .hud-nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
  }

  .hud-nav-title {
    font-size: 13px;
    font-weight: 600;
    color: var(--text-soft);
    display: flex;
    align-items: center;
    gap: 7px;
  }

  .live-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--ok);
  }

  .hud-actions {
    display: flex;
    gap: 8px;
  }

  .btn-pill {
    padding: 6px 12px;
    font-size: 12.5px;
    font-weight: 600;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--surface-2);
    border: 1px solid var(--border-strong);
    color: var(--text);
  }

  .btn-pill:hover {
    background: #1e293b;
    border-color: var(--accent);
    color: #fff;
  }

  .btn-pill.accent {
    background: rgba(56, 189, 248, 0.12);
    border-color: rgba(56, 189, 248, 0.4);
    color: #bae6fd;
  }

  .btn-pill.accent:hover {
    background: rgba(56, 189, 248, 0.22);
    border-color: var(--accent);
  }

  /* Títulos de secção com respiro */
  .section {
    display: flex;
    flex-direction: column;
    gap: 9px;
  }

  .section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
  }

  .section-title {
    font-size: 12.5px;
    font-weight: 700;
    color: var(--text-soft);
    letter-spacing: 0.01em;
  }

  .section-sub {
    font-size: 11.5px;
    color: var(--muted);
  }

  /* ---------- Estado Agora (Banner humano) ---------- */
  .status-card {
    border-radius: var(--radius-lg);
    padding: 12px 14px;
    background: rgba(16, 185, 129, 0.10);
    border: 1px solid rgba(16, 185, 129, 0.32);
    display: flex;
    gap: 11px;
    align-items: flex-start;
    transition: background .2s ease, border-color .2s ease;
  }

  .status-card.neutral {
    background: rgba(148, 163, 184, 0.08);
    border-color: var(--border-strong);
  }

  .status-card.warn {
    background: rgba(245, 158, 11, 0.11);
    border-color: rgba(245, 158, 11, 0.38);
  }

  .status-card.danger {
    background: rgba(239, 68, 68, 0.12);
    border-color: rgba(239, 68, 68, 0.42);
  }

  .status-icon {
    font-size: 17px;
    line-height: 1.25;
    flex: none;
  }

  .status-title {
    font-size: 13.5px;
    font-weight: 700;
    color: var(--text);
    line-height: 1.3;
  }

  .status-desc {
    font-size: 12.5px;
    color: var(--text-soft);
    margin-top: 3px;
    line-height: 1.45;
  }

  /* ---------- Velocidade Real + 6 Modelos ---------- */
  .real-hero {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.92), rgba(15, 23, 42, 0.98));
    border: 1px solid var(--border-strong);
    border-radius: var(--radius-lg);
    padding: 13px 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }

  .real-label {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--muted);
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .real-speed {
    font-size: 28px;
    font-weight: 800;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    color: #fff;
    line-height: 1.15;
    margin-top: 3px;
  }

  .real-speed .unit {
    font-size: 14px;
    font-weight: 600;
    color: var(--muted);
    margin-left: 3px;
  }

  .real-meta {
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 3px;
  }

  .real-right {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 7px;
    text-align: right;
  }

  .drive-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: rgba(15, 23, 42, 0.85);
    border: 1.5px solid var(--border-strong);
    color: var(--text);
    white-space: nowrap;
  }

  .drive-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex: none;
  }

  .closest-note {
    font-size: 11.5px;
    color: var(--text-soft);
    font-variant-numeric: tabular-nums;
  }

  .closest-note b {
    color: #fff;
  }

  .models-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px 8px;
    padding-top: 4px;
  }

  .m-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 11px 11px 10px;
    position: relative;
    transition: border-color .18s ease, background .18s ease, box-shadow .18s ease;
  }

  .m-card.best {
    background: rgba(30, 41, 59, 0.96);
    border-color: rgba(250, 204, 21, 0.72);
    box-shadow: 0 0 0 1px rgba(250, 204, 21, 0.22), 0 6px 18px -8px rgba(0, 0, 0, 0.65);
  }

  .m-head {
    display: flex;
    align-items: center;
    gap: 4px;
  }

  .m-name {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--text-soft);
    display: flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
  }

  .m-card.best .m-name {
    color: #fff;
  }

  .best-tag {
    display: none;
    position: absolute;
    top: -9px;
    right: 8px;
    font-size: 9.5px;
    font-weight: 700;
    color: #fef08a;
    background: #1e293b;
    border: 1px solid rgba(250, 204, 21, 0.65);
    border-radius: 999px;
    padding: 1px 7px;
    white-space: nowrap;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.4);
  }

  .m-card.best .best-tag {
    display: inline-block;
  }

  .m-val {
    font-size: 17px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: var(--text);
    margin-top: 5px;
  }

  .m-diff {
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .m-diff.close { color: #6ee7b7; }
  .m-diff.warn { color: #fcd34d; }
  .m-diff.far { color: #fda4af; }

  .swatch {
    width: 9px;
    height: 9px;
    border-radius: 3px;
    flex: none;
    display: inline-block;
  }

  /* ---------- Gráfico Interativo ---------- */
  .chart-panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 11px 12px 10px;
  }

  .chart-tools {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 8px;
    flex-wrap: wrap;
  }

  .chart-tools-group {
    display: flex;
    align-items: center;
    gap: 5px;
  }

  .chart-tools button, .chart-tools select {
    padding: 4px 8px;
    font-size: 11.5px;
    border-radius: 7px;
    background: var(--surface-2);
    border-color: var(--border);
  }

  .chart-tools button:hover, .chart-tools select:hover {
    background: #1e293b;
    border-color: var(--border-strong);
  }

  .btn-download {
    color: #bae6fd !important;
    border-color: rgba(56, 189, 248, 0.32) !important;
    font-weight: 600;
  }

  .chart-box {
    height: 225px;
    position: relative;
  }

  .chart-hint {
    font-size: 11px;
    color: var(--muted);
    margin-top: 6px;
    text-align: center;
  }

  /* ---------- Co-piloto (Resumo ao vivo) ---------- */
  .copilot {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 13px 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .narr {
    font-size: 13px;
    line-height: 1.55;
    color: var(--text-soft);
  }

  .narr b {
    color: #fff;
    font-weight: 600;
  }

  .feed {
    list-style: none;
    max-height: 148px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 6px;
    border-top: 1px solid var(--border);
    padding-top: 9px;
  }

  .feed li {
    font-size: 12px;
    line-height: 1.45;
    padding: 7px 10px;
    border-radius: var(--radius-sm);
    background: var(--surface-2);
    border-left: 3px solid #64748b;
    color: var(--text-soft);
  }

  .feed li.critical { border-left-color: var(--danger); background: rgba(239, 68, 68, 0.08); }
  .feed li.warning  { border-left-color: var(--warn); background: rgba(245, 158, 11, 0.08); }
  .feed li.info     { border-left-color: var(--accent); }

  .feed li .t {
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    font-weight: 600;
    margin-right: 6px;
  }

  .feed li .hyp {
    display: block;
    color: var(--muted);
    font-size: 11.5px;
    margin-top: 3px;
  }

  /* ---------- Detalhes técnicos (recolhível para não poluir) ---------- */
  details.tech-details {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 9px 12px;
  }

  details.tech-details summary {
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    cursor: pointer;
    list-style: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  details.tech-details summary::-webkit-details-marker { display: none; }
  details.tech-details summary::after { content: "Mostrar ▾"; font-size: 11px; color: var(--accent); }
  details.tech-details[open] summary::after { content: "Ocultar ▴"; }
  details.tech-details summary:hover { color: var(--text-soft); }

  .tech-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-top: 10px;
  }

  .tech-card {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 8px 10px;
  }

  .tech-k { font-size: 10.5px; color: var(--muted); }
  .tech-v { font-size: 14px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .tech-s { font-size: 10.5px; color: var(--muted); margin-top: 2px; font-variant-numeric: tabular-nums; }
  #accelCard { border-left: 3px solid #64748b; }

  /* ---------- Mapa: Marcador e Legenda ---------- */
  .car-wrap {
    width: 30px;
    height: 30px;
    display: flex;
    align-items: center;
    justify-content: center;
    transition: transform .15s linear;
  }

  .map-legend {
    background: rgba(15, 23, 42, 0.92);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 12px;
    padding: 10px 13px;
    color: var(--text);
    font-size: 12px;
    line-height: 1.55;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    min-width: 210px;
  }

  .map-legend .lt {
    font-size: 11px;
    font-weight: 700;
    color: var(--text-soft);
    margin-bottom: 6px;
    letter-spacing: 0.02em;
  }

  .map-legend .leg-row {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 3px;
  }

  .map-legend .ln {
    display: inline-block;
    width: 20px;
    height: 5px;
    border-radius: 999px;
    flex: none;
  }

  .map-legend .leg-name {
    font-weight: 600;
    color: #fff;
  }

  .map-legend .leg-desc {
    color: var(--muted);
    font-size: 11px;
    margin-left: auto;
    padding-left: 8px;
  }

  /* ---------- Modal de Rankings & Veredito ---------- */
  .modal-bg {
    position: fixed;
    inset: 0;
    background: rgba(2, 6, 23, 0.78);
    backdrop-filter: blur(4px);
    -webkit-backdrop-filter: blur(4px);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 2000;
    padding: 16px;
  }

  .modal-bg.open { display: flex; }

  .modal {
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-radius: 16px;
    padding: 22px 26px 26px;
    width: min(1080px, 96vw);
    max-height: 90vh;
    overflow-y: auto;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.55);
  }

  .modal-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
  }

  .modal h2 {
    font-size: 20px;
    font-weight: 800;
    letter-spacing: -0.01em;
  }

  .modal .sub {
    color: var(--muted);
    font-size: 13px;
    margin-top: 4px;
    line-height: 1.45;
  }

  .modal h3 {
    font-size: 14px;
    font-weight: 700;
    margin: 20px 0 10px;
    color: var(--text);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }

  .tabs {
    display: flex;
    gap: 6px;
    margin: 18px 0 18px;
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }

  .tab {
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0;
    padding: 10px 14px;
    color: var(--muted);
    font-size: 13px;
    font-weight: 600;
  }

  .tab:hover { background: transparent; color: var(--text); }
  .tab[aria-selected="true"] { color: var(--accent); border-bottom-color: var(--accent); }

  .kpis {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 10px;
    margin-bottom: 10px;
  }

  .kpi {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 13px 15px;
  }

  .kpi.gold {
    border-color: rgba(234, 179, 8, 0.5);
    background: linear-gradient(180deg, rgba(234, 179, 8, 0.08), rgba(15, 23, 42, 0.96));
  }

  .kpi.clickable { cursor: pointer; }
  .kpi.clickable:hover { border-color: var(--accent); background: #162236; }

  .kpi .k { font-size: 11.5px; font-weight: 600; color: var(--muted); }
  .kpi .v { font-size: 19px; font-weight: 800; margin-top: 5px; display: flex; align-items: center; gap: 8px; font-variant-numeric: tabular-nums; }
  .kpi .s { font-size: 12px; color: var(--text-soft); margin-top: 4px; font-variant-numeric: tabular-nums; line-height: 1.4; }

  .winner {
    background: linear-gradient(135deg, rgba(234, 179, 8, 0.14), rgba(15, 23, 42, 0.98) 55%);
    border: 1.5px solid rgba(234, 179, 8, 0.58);
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 16px;
  }

  .winner .big {
    font-size: 34px;
    width: 54px;
    height: 54px;
    border-radius: 14px;
    background: rgba(234, 179, 8, 0.14);
    display: flex;
    align-items: center;
    justify-content: center;
    flex: none;
  }

  .winner .eyebrow { font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #fde047; }
  .winner .name { font-size: 22px; font-weight: 800; display: flex; align-items: center; gap: 9px; margin-top: 3px; }
  .winner .verdict-text { font-size: 13px; color: var(--text-soft); margin-top: 5px; line-height: 1.5; }

  .toggle-tech {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12px;
    font-weight: 500;
    color: var(--muted);
    cursor: pointer;
    user-select: none;
  }

  .toggle-tech input { accent-color: var(--accent); cursor: pointer; }

  .table-wrap {
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--card);
  }

  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    font-variant-numeric: tabular-nums;
  }

  th {
    text-align: left;
    color: var(--muted);
    font-weight: 600;
    font-size: 11.5px;
    padding: 10px 12px;
    border-bottom: 1px solid var(--border-strong);
    background: rgba(30, 41, 59, 0.45);
    white-space: nowrap;
  }

  td {
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    color: var(--text-soft);
  }

  tbody tr:last-child td { border-bottom: none; }
  td.num, th.num { text-align: right; }

  td.model-cell {
    font-weight: 600;
    color: var(--text);
    white-space: nowrap;
  }

  td.best-cell {
    font-weight: 700;
    color: #fef08a;
    background: rgba(234, 179, 8, 0.07);
  }

  tr.top td {
    background: rgba(234, 179, 8, 0.06);
    color: var(--text);
  }

  tr.click { cursor: pointer; transition: background .12s ease; }
  tr.click:hover td { background: rgba(56, 189, 248, 0.10); color: #fff; }

  .muted { color: var(--muted); }
  .sub-val { display: block; font-size: 10.5px; color: var(--muted); font-weight: 400; margin-top: 1px; }

  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    margin: 2px 4px 2px 0;
    border: 1px solid rgba(234, 179, 8, 0.42);
    color: #fde68a;
    background: rgba(234, 179, 8, 0.12);
    white-space: nowrap;
  }

  .chip {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 500;
    border: 1px solid var(--border-strong);
    color: var(--text-soft);
    background: var(--surface-2);
    white-space: nowrap;
  }

  .stack {
    display: flex;
    height: 9px;
    border-radius: 999px;
    overflow: hidden;
    min-width: 120px;
    gap: 2px;
    background: rgba(148, 163, 184, 0.12);
  }

  .stack span { display: block; height: 100%; }

  .bar-track {
    width: 100%;
    min-width: 72px;
    height: 7px;
    background: rgba(148, 163, 184, 0.14);
    border-radius: 999px;
    overflow: hidden;
  }

  .bar { height: 100%; border-radius: 999px; }

  .two-col {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-top: 6px;
  }

  .legend-inline {
    display: flex;
    gap: 16px;
    font-size: 12px;
    color: var(--muted);
    margin-top: 9px;
    flex-wrap: wrap;
  }

  .legend-inline span {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }

  .note {
    color: var(--muted);
    font-size: 12px;
    margin-top: 12px;
    line-height: 1.55;
  }

  /* ---------- Layout em 3 áreas: 1 Mapa · 2 Previsão · 3 Monitor de Anomalias ---------- */
  .map-pane { flex: 1; display: flex; flex-direction: column; min-width: 0; min-height: 0; }
  .map-pane #map { flex: 1; height: auto; min-height: 0; }
  .pane-bar { display: flex; align-items: center; gap: 10px; padding: 10px 18px; background: var(--surface); border-bottom: 1px solid var(--border); }
  .pane-num { width: 22px; height: 22px; border-radius: 7px; background: rgba(56, 189, 248, 0.14); color: #bae6fd; font-size: 12px; font-weight: 800; display: inline-flex; align-items: center; justify-content: center; flex: none; }
  .pane-title { font-size: 14px; font-weight: 700; }
  .pane-hint { margin-left: auto; font-size: 12px; color: var(--muted); }
  .hud { padding: 16px 20px 24px; gap: 18px; }
  .hud-tabs { display: grid; grid-template-columns: 1fr 1fr; gap: 4px; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 4px; flex: none; }
  .hud-tab { display: flex; align-items: center; justify-content: center; gap: 8px; padding: 10px 8px; border-radius: 9px; border: none; background: transparent; color: var(--muted); font-weight: 700; font-size: 13px; }
  .hud-tab:hover { background: rgba(148, 163, 184, 0.08); color: var(--text); }
  .hud-tab[aria-selected="true"] { background: var(--surface-2); color: var(--text); box-shadow: inset 0 0 0 1px var(--border-strong); }
  .tab-badge { font-size: 11px; font-weight: 700; padding: 1px 8px; border-radius: 999px; }
  .s0.tab-badge, .sev-pill.s0 { background: rgba(16, 185, 129, 0.14); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.4); }
  .s1.tab-badge, .sev-pill.s1 { background: rgba(245, 158, 11, 0.14); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.45); }
  .s2.tab-badge, .sev-pill.s2 { background: rgba(239, 68, 68, 0.16); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.5); }
  .pane { display: flex; flex-direction: column; gap: 18px; }
  .pane[hidden] { display: none; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px 16px 18px; display: flex; flex-direction: column; gap: 14px; }
  .card-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
  .card-title { font-size: 14px; font-weight: 700; color: var(--text); }
  .card-sub { font-size: 12px; color: var(--muted); }
  .card-actions { display: flex; gap: 8px; }
  .card .chart-tools { margin: 0; }
  .sev-pill { font-size: 12px; font-weight: 700; padding: 3px 11px; border-radius: 999px; }
  .an-source { font-size: 12.5px; color: var(--text-soft); background: rgba(56, 189, 248, 0.07); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 12px; padding: 11px 13px; line-height: 1.55; }
  .an-source b { color: #e0f2fe; }
  .gauge-row { display: flex; align-items: center; gap: 18px; }
  .gauge-num { font-size: 42px; font-weight: 800; font-variant-numeric: tabular-nums; line-height: 1; min-width: 96px; }
  .gauge-num small { font-size: 17px; color: var(--muted); font-weight: 600; margin-left: 2px; }
  .gauge-side { flex: 1; display: flex; flex-direction: column; gap: 6px; }
  .meter { height: 10px; border-radius: 999px; background: rgba(148, 163, 184, 0.14); position: relative; overflow: hidden; }
  .meter > span { display: block; height: 100%; width: 0; border-radius: 999px; background: var(--ok); transition: width .25s ease, background .25s ease; }
  .meter > i { position: absolute; top: 0; bottom: 0; width: 2px; background: rgba(15, 23, 42, 0.9); }
  .meter-scale { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); }
  .an-explain { font-size: 13.5px; color: var(--text-soft); line-height: 1.55; }
  .an-explain b { color: var(--text); }
  .trip-kpis { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .trip-kpi { background: var(--surface-2); border-radius: 10px; padding: 10px 12px; }
  .trip-kpi .k { font-size: 11.5px; color: var(--muted); font-weight: 600; }
  .trip-kpi .v { font-size: 20px; font-weight: 800; margin-top: 3px; font-variant-numeric: tabular-nums; }
  .share-bar { display: flex; height: 8px; border-radius: 999px; overflow: hidden; gap: 2px; background: rgba(148, 163, 184, 0.12); }
  .share-bar span { display: block; height: 100%; }
  .share-legend { display: flex; gap: 14px; font-size: 12px; color: var(--muted); flex-wrap: wrap; }
  .share-legend span { display: inline-flex; align-items: center; gap: 6px; }
  .share-legend i { width: 9px; height: 9px; border-radius: 3px; display: inline-block; }
  .an-strip canvas { width: 100%; height: 56px; display: block; cursor: pointer; border-radius: 8px; background: var(--surface-2); }
  .strip-hint { font-size: 11.5px; color: var(--muted); margin-top: 6px; }
  .ep-list { list-style: none; display: flex; flex-direction: column; gap: 8px; }
  .ep-list li { display: grid; grid-template-columns: auto 1fr auto; gap: 12px; align-items: center; background: var(--surface-2); border: 1px solid transparent; border-radius: 10px; padding: 10px 12px; font-size: 13px; color: var(--text-soft); cursor: pointer; }
  .ep-list li:hover { border-color: var(--accent); }
  .ep-list li.empty { display: block; cursor: default; color: var(--muted); }
  .ep-list li.empty:hover { border-color: transparent; }
  .ep-time { font-weight: 700; color: var(--text); font-variant-numeric: tabular-nums; }
  .ep-peak { font-weight: 800; color: #fca5a5; font-variant-numeric: tabular-nums; }
  .ctx-rows { display: flex; flex-direction: column; gap: 12px; }
  .ctx-row { display: grid; grid-template-columns: 28px 1fr; gap: 10px; font-size: 13px; line-height: 1.55; color: var(--text-soft); }
  .ctx-ico { width: 28px; height: 28px; border-radius: 8px; background: var(--surface-2); display: flex; align-items: center; justify-content: center; }
  .ctx-k { font-size: 11px; color: var(--muted); font-weight: 700; text-transform: uppercase; letter-spacing: .05em; margin-bottom: 2px; }
  .ctx-row b { color: var(--text); }
  .ctx-md h4 { font-size: 13px; color: var(--text); margin: 8px 0 2px; }
  .ctx-md p { margin: 2px 0; }
  .ctx-md ul, .check-list { margin: 4px 0 0 18px; }
  .mode-pill { font-size: 11px; font-weight: 700; padding: 2px 9px; border-radius: 999px; border: 1px solid var(--border-strong); color: var(--text-soft); background: var(--surface-2); }
  .mode-pill:empty { display: none; }
  .about { font-size: 12.5px; color: var(--text-soft); line-height: 1.6; margin-top: 10px; }
  .about table { margin-top: 8px; }
  .leg-dot-anom { width: 12px; height: 12px; border-radius: 50%; background: #ef4444; border: 2px solid #fff; display: inline-block; flex: none; }

  @media (max-width: 900px) {
    .map-pane { flex: none; }
    .map-pane #map { flex: none; height: 48vh; min-height: 320px; }
    .pane-hint { display: none; }
  }

  @media (max-width: 1040px) {
    .two-col { grid-template-columns: 1fr; }
  }

  @media (max-width: 900px) {
    body { height: auto; overflow: auto; }
    .main { flex-direction: column; overflow: visible; }
    #map { height: 48vh; min-height: 320px; }
    .hud { width: 100%; border-left: none; border-top: 1px solid var(--border); overflow: visible; }
  }
</style>
</head>
<body>

<header>
  <div class="brand"><span class="brand-dot" aria-hidden="true"></span>Radar de Condução</div>
  <div class="header-controls">
    <select id="tripSelect" title="Escolher viagem" aria-label="Escolher viagem"></select>
    <button id="playBtn" class="btn-primary" type="button">▶ Start</button>
    <div class="seg-speed" role="group" aria-label="Velocidade de reprodução">
      <button type="button" class="speed-opt" data-ms="1000" aria-pressed="false" title="Tempo real (1x)">1x</button>
      <button type="button" class="speed-opt active" data-ms="200" aria-pressed="true" title="5 vezes mais rápido (5x)">5x</button>
    </div>
  </div>
  <div class="timeline">
    <span id="timeLabel" class="time-pill">00:00 / 00:00</span>
    <input type="range" id="scrubber" min="0" max="100" value="0" aria-label="Posição na viagem">
  </div>
</header>

<div class="main">
  <section class="map-pane" aria-labelledby="mapTitle">
    <div class="pane-bar">
      <span class="pane-num">1</span>
      <h2 class="pane-title" id="mapTitle">Mapa &amp; Rasto de Condução</h2>
      <span class="pane-hint">Cor do rasto = estado da condução · ponto vermelho = anomalia</span>
    </div>
    <div id="map"></div>
  </section>

  <aside class="hud" aria-label="Previsão dos modelos e monitor de anomalias">
    <div class="hud-tabs" role="tablist" aria-label="Painéis">
      <button type="button" class="hud-tab" role="tab" id="htab-pred" data-pane="pred" aria-selected="true" aria-controls="pane-pred">
        <span class="pane-num">2</span>Previsão dos 6 Modelos
      </button>
      <button type="button" class="hud-tab" role="tab" id="htab-anom" data-pane="anom" aria-selected="false" aria-controls="pane-anom">
        <span class="pane-num">3</span>Monitor de Anomalias <span class="tab-badge s0" id="anTabBadge">—</span>
      </button>
    </div>

    <div class="pane" id="pane-pred" role="tabpanel" aria-labelledby="htab-pred">
      <div id="statusBanner" class="status-card neutral" role="status">
        <div class="status-icon" id="statusIcon">⏱️</div>
        <div>
          <div class="status-title" id="statusTitle">A preparar análise da viagem</div>
          <div class="status-desc" id="statusDesc">Carregue em ▶ Start ou mova a barra de tempo para acompanhar as previsões.</div>
        </div>
      </div>

      <section class="card">
        <div class="card-head">
          <span class="card-title">Velocidade real vs. 6 modelos</span>
          <span class="card-actions">
            <button id="analyticsBtn" class="btn-pill accent" type="button" title="Ver rankings por tipo de via e velocidade">🏆 Rankings</button>
            <button id="verdictBtn" class="btn-pill" type="button" title="Ver qual modelo venceu esta viagem">🏁 Veredito</button>
          </span>
        </div>
        <div class="real-hero">
          <div>
            <div class="real-label"><span class="swatch" style="background:#f8fafc"></span>Velocidade real</div>
            <div class="real-speed"><span id="valReal">--</span><span class="unit">km/h</span></div>
            <div class="real-meta" id="subObs">Sinal GPS</div>
          </div>
          <div class="real-right">
            <div class="drive-pill" id="driveState" role="status">
              <span class="drive-dot" id="driveDot" style="background:#94a3b8"></span>
              <span id="driveText">—</span>
            </div>
            <div class="closest-note" id="closestNote">A aguardar previsão…</div>
          </div>
        </div>
        <div class="models-grid" id="cards"></div>
      </section>

      <section class="card">
        <div class="card-head">
          <span class="card-title" id="chartTitle">Evolução da velocidade · últimos 60 s</span>
          <button id="downloadBtn" class="btn-download" type="button" title="Guardar o gráfico em imagem PNG de alta resolução">⬇ PNG</button>
        </div>
        <div class="chart-tools">
          <div class="chart-tools-group">
            <select id="winSelect" title="Janela de tempo do gráfico" aria-label="Janela de tempo do gráfico">
              <option value="30">Últimos 30 s</option>
              <option value="60" selected>Últimos 60 s</option>
              <option value="120">Últimos 2 min</option>
              <option value="300">Últimos 5 min</option>
            </select>
            <button id="zoomIn" type="button" title="Aproximar gráfico" aria-label="Aproximar gráfico">＋</button>
            <button id="zoomOut" type="button" title="Afastar gráfico" aria-label="Afastar gráfico">－</button>
            <button id="zoomReset" type="button" title="Repor zoom" aria-label="Repor zoom">Repor</button>
          </div>
        </div>
        <div class="chart-box"><canvas id="speedChart" role="img" aria-label="Gráfico da velocidade real comparada com as previsões dos modelos"></canvas></div>
        <div class="chart-hint">Clique num modelo na legenda para o ocultar · Ctrl + roda para aproximar</div>
      </section>

      <details class="tech-details">
        <summary>Resumo ao vivo (co-piloto)</summary>
        <div class="copilot">
          <div class="narr" id="narrative">—</div>
          <ul class="feed" id="feed"></ul>
        </div>
      </details>

      <details class="tech-details">
        <summary>Sensores do veículo</summary>
        <div class="tech-grid">
          <div class="tech-card" id="accelCard">
            <div class="tech-k">Aceleração</div>
            <div class="tech-v" id="valAccel">0.00 m/s²</div>
            <div class="tech-s" id="subG">IMU: 0 / 0 / 0 mG</div>
          </div>
          <div class="tech-card">
            <div class="tech-k">Taxa de viragem</div>
            <div class="tech-v" id="valYaw">0.0 °/s</div>
            <div class="tech-s" id="subYawRad">0.000 rad/s</div>
          </div>
          <div class="tech-card">
            <div class="tech-k">Direção (rumo)</div>
            <div class="tech-v" id="valHead">0°</div>
            <div class="tech-s" id="subUtc">UTC --:--:--</div>
          </div>
        </div>
      </details>
    </div>

    <div class="pane" id="pane-anom" role="tabpanel" aria-labelledby="htab-anom" hidden>
      <div class="an-source">🧠 Deteção feita pelo <b>Detetor Neural</b>: um autoencoder por veículo que aprendeu o que é condução habitual em V1 e V2 (com qualquer condutor).</div>

      <section class="card" aria-live="polite">
        <div class="card-head"><span class="card-title">Agora</span><span class="sev-pill s0" id="anNowSev">Normal</span></div>
        <div class="gauge-row">
          <div class="gauge-num" id="anNowScore">0<small>%</small></div>
          <div class="gauge-side">
            <div class="meter" aria-hidden="true"><span id="anNowBar"></span><i style="left:50%"></i><i style="left:75%"></i></div>
            <div class="meter-scale"><span>Normal</span><span>Atenção 50%</span><span>Anomalia 75%</span></div>
          </div>
        </div>
        <div class="an-explain" id="anNowText">—</div>
      </section>

      <section class="card">
        <div class="card-head"><span class="card-title">Esta viagem</span><span class="sev-pill s0" id="anTripSev">Normal</span></div>
        <div id="anTripBody"></div>
        <div class="an-strip">
          <canvas id="anStrip" height="56" role="img" aria-label="Score de anomalia ao longo da viagem"></canvas>
          <div class="strip-hint">Score ao longo da viagem · clique para saltar para esse momento</div>
        </div>
      </section>

      <section class="card">
        <div class="card-head"><span class="card-title">Episódios de anomalia</span><span class="card-sub" id="anEpCount"></span></div>
        <ul class="ep-list" id="anEpisodes"></ul>
      </section>

      <section class="card">
        <div class="card-head"><span class="card-title">Avaliação Contextual Externa</span><span class="mode-pill" id="anCtxMode"></span></div>
        <div id="anContext"></div>
      </section>

      <details class="tech-details">
        <summary>Sobre o detetor neural</summary>
        <div class="about" id="anAbout"></div>
      </details>
    </div>
  </aside>
</div>

<div class="modal-bg" id="anModal" role="dialog" aria-modal="true" aria-labelledby="anTitle">
  <div class="modal">
    <div class="modal-head">
      <div>
        <h2 id="anTitle">Rankings & Veredito dos Modelos</h2>
        <div class="sub">Comparação dos __NMODELS__ modelos em todas as viagens avaliadas. O erro médio indica quantos km/h a previsão se afastou da velocidade real — quanto menor, mais certeiro.</div>
      </div>
      <button type="button" data-close>✕ Fechar</button>
    </div>
    <div class="tabs" role="tablist">
      <button class="tab" type="button" role="tab" id="tab-models" data-tab="models" aria-selected="true">🏆 Ranking por Tipo de Via</button>
      <button class="tab" type="button" role="tab" id="tab-drive" data-tab="drive" aria-selected="false">🚗 Mais Rápidos & Mais Devagar</button>
      <button class="tab" type="button" role="tab" id="tab-race" data-tab="race" aria-selected="false">🏁 Veredito desta Viagem</button>
    </div>
    <div id="anBody" role="tabpanel"></div>
  </div>
</div>

<script id="payload" type="application/json">__PAYLOAD__</script>
<script id="tripsdata" type="application/json">__TRIPS__</script>
<script>
const P = JSON.parse(document.getElementById('payload').textContent);
const TRIPS = JSON.parse(document.getElementById('tripsdata').textContent);
const MODELS = P.models;
const REG = P.regimes;
const REG_COLOR = { urb: '#94a3b8', nac: '#38bdf8', ae: '#a78bfa' };

const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmtTime = sec => `${String(Math.floor(sec / 60)).padStart(2, '0')}:${String(sec % 60).padStart(2, '0')}`;
const fmtDur = sec => {
  const h = Math.floor(sec / 3600), m = Math.floor(sec % 3600 / 60), s = sec % 60;
  return h ? `${h}h ${String(m).padStart(2, '0')}m ${String(s).padStart(2, '0')}s` : `${m}m ${String(s).padStart(2, '0')}s`;
};
const sgn = x => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(2);
const mean = a => a.length ? a.reduce((s, x) => s + x, 0) / a.length : NaN;
const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
const sw = c => `<span class="swatch" style="background:${c}"></span>`;
const regLabel = k => REG.find(r => r.key === k).label;
const regShort = k => k === 'urb' ? 'Urbano' : k === 'nac' ? 'Nacional' : 'Autoestrada';
const rankMedal = k => k === 0 ? '🥇' : k === 1 ? '🥈' : k === 2 ? '🥉' : `${k + 1}.º`;

// ---------------- Mapa ----------------
const map = L.map('map').setView([39.9, -8.3], 13);
const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', { attribution: '© OpenStreetMap' }).addTo(map);
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', { attribution: '© Esri Satellite' });
L.control.layers({ 'Mapa de Ruas': osm, 'Vista Satélite': sat }).addTo(map);
const fullTrackLayer = L.layerGroup().addTo(map);
const trailLayer = L.layerGroup().addTo(map);
let carMarker = null;

// ---------------- Seletor de viagens (apenas viagem, veículo e duração) ----------------
const tripSelect = document.getElementById('tripSelect');
P.trips.forEach(t => {
  const o = document.createElement('option');
  o.value = t.id;
  o.textContent = `${t.id} · Veículo ${t.vehicle} · ${fmtDur(t.n - 1)}`;
  tripSelect.appendChild(o);
});

// ---------------- 4 estados da condução (rasto do mapa) ----------------
const STOP_KMH = 4.0, ACC_TH = 0.5;
const DRIVE = {
  stop:   { color: '#a855f7', label: 'Paragem',         desc: 'parado ou quase parado' },
  cruise: { color: '#10b981', label: 'Ritmo Constante', desc: 'velocidade estável' },
  accel:  { color: '#38bdf8', label: 'Aceleração',      desc: 'a ganhar velocidade' },
  decel:  { color: '#ef4444', label: 'Desaceleração',   desc: 'a abrandar ou travar' },
};
function driveState(i) {
  const v = T.spd[i], a = T.acc[i];
  if (v == null || v < STOP_KMH) return 'stop';
  if (a != null && a <= -ACC_TH) return 'decel';
  if (a != null && a >= ACC_TH) return 'accel';
  return 'cruise';
}
const legend = L.control({ position: 'bottomleft' });
legend.onAdd = () => {
  const d = L.DomUtil.create('div', 'map-legend');
  d.innerHTML = '<div class="lt">Cor do rasto no mapa</div>' + ['stop', 'cruise', 'accel', 'decel'].map(k =>
    `<div class="leg-row"><span class="ln" style="background:${DRIVE[k].color}"></span>` +
    `<span class="leg-name">${DRIVE[k].label}</span><span class="leg-desc">${DRIVE[k].desc}</span></div>`).join('') +
    '<div class="leg-row"><span class="leg-dot-anom"></span><span class="leg-name">Anomalia</span><span class="leg-desc">detetor neural</span></div>';
  L.DomEvent.disableClickPropagation(d);
  return d;
};
legend.addTo(map);

// ---------------- Cartões dos 6 modelos ----------------
document.getElementById('cards').innerHTML = MODELS.map((m, i) => `
  <div class="m-card" id="card${i}" style="border-top:3px solid ${m.color}">
    <div class="m-head">
      <div class="m-name">${sw(m.color)}${esc(m.label)}</div>
      <span class="best-tag">★ Mais perto</span>
    </div>
    <div class="m-val" id="pv${i}">-- km/h</div>
    <div class="m-diff" id="rs${i}">A aguardar…</div>
  </div>`).join('');

// ---------------- Gráfico interativo de velocidade ----------------
if (window.ChartZoom) Chart.register(window.ChartZoom);
const HAS_ZOOM = !!(Chart.registry && Chart.registry.plugins.get('zoom'));
const bgPlugin = {
  id: 'bgFill',
  beforeDraw: c => {
    const x = c.ctx; x.save(); x.globalCompositeOperation = 'destination-over';
    x.fillStyle = '#0f172a'; x.fillRect(0, 0, c.width, c.height); x.restore();
  }
};
let pausedByZoom = false;
const speedChart = new Chart(document.getElementById('speedChart'), {
  type: 'line',
  plugins: [bgPlugin],
  data: {
    datasets: [
      { label: 'Velocidade real', data: [], borderColor: '#f8fafc', backgroundColor: '#f8fafc', borderWidth: 2.6, pointRadius: 0, pointHoverRadius: 4, tension: 0.2 },
      ...MODELS.map(m => ({
        label: m.label, data: [], borderColor: m.color, backgroundColor: m.color, borderWidth: 1.9,
        pointRadius: 0, pointHoverRadius: 4, tension: 0.2, spanGaps: false
      }))
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false, animation: false, parsing: false, normalized: true,
    interaction: { mode: 'index', axis: 'x', intersect: false },
    scales: {
      x: {
        type: 'linear',
        grid: { display: false },
        ticks: { color: '#94a3b8', font: { size: 10 }, maxTicksLimit: 7, callback: v => fmtTime(Math.round(v)) }
      },
      y: {
        grid: { color: 'rgba(148, 163, 184, 0.10)' },
        border: { display: false },
        ticks: { color: '#94a3b8', font: { size: 10.5 } },
        title: { display: true, text: 'km/h', color: '#94a3b8', font: { size: 10.5 } }
      }
    },
    plugins: {
      legend: { labels: { color: '#e2e8f0', boxWidth: 10, boxHeight: 3, usePointStyle: false, padding: 10, font: { size: 11 } } },
      title: { display: false, color: '#f8fafc', font: { size: 13, weight: '600' } },
      tooltip: {
        backgroundColor: 'rgba(15, 23, 42, 0.96)',
        borderColor: 'rgba(148, 163, 184, 0.35)',
        borderWidth: 1,
        padding: 10,
        titleColor: '#f8fafc',
        bodyColor: '#e2e8f0',
        footerColor: '#94a3b8',
        bodyFont: { size: 11.5 },
        itemSort: (a, b) => a.datasetIndex - b.datasetIndex,
        callbacks: {
          title: it => {
            const s = Math.round(it[0].parsed.x);
            return `Tempo ${fmtTime(s)} · ${T.utc[s]} UTC`;
          },
          label: it => {
            const v = it.parsed.y;
            if (v == null) return null;
            if (it.datasetIndex === 0) return ` Velocidade real: ${v.toFixed(1)} km/h`;
            const real = T.spd[Math.round(it.parsed.x)];
            const diff = v - real;
            const desc = Math.abs(diff) < 0.4
              ? 'praticamente exato'
              : (diff > 0 ? `${diff.toFixed(1)} km/h acima do real` : `${Math.abs(diff).toFixed(1)} km/h abaixo do real`);
            return ` ${it.dataset.label}: ${v.toFixed(1)} km/h (${desc})`;
          },
          footer: it => {
            const s = Math.round(it[0].parsed.x);
            return T.obs[s] === 1 ? 'Medição direta do GPS' : 'Posição estimada entre leituras GPS';
          }
        }
      },
      zoom: {
        limits: { x: { min: 'original', max: 'original', minRange: 10 } },
        pan: { enabled: true, mode: 'x', onPanStart: () => { pauseForZoom(); return true; } },
        zoom: {
          mode: 'x',
          wheel: { enabled: true, modifierKey: 'ctrl' },
          pinch: { enabled: true },
          onZoomStart: () => { pauseForZoom(); return true; }
        }
      }
    }
  }
});

function pauseForZoom() { if (timer) { stopPlay(); pausedByZoom = true; } }
const chartWin = () => parseInt(document.getElementById('winSelect').value, 10);

function updateChart(i) {
  const w = chartWin(), s0 = Math.max(0, i - w);
  const pts = arr => { const out = []; for (let k = s0; k <= i; k++) out.push({ x: k, y: arr[k] }); return out; };
  speedChart.data.datasets[0].data = pts(T.spd);
  MODELS.forEach((m, k) => speedChart.data.datasets[k + 1].data = pts(T.pred[m.run]));
  if (HAS_ZOOM && speedChart.isZoomedOrPanned && speedChart.isZoomedOrPanned()) speedChart.resetZoom('none');
  speedChart.options.scales.x.min = s0;
  speedChart.options.scales.x.max = Math.max(i, s0 + 10);
  speedChart.update('none');
  document.getElementById('chartTitle').textContent = `Evolução da velocidade · últimos ${w >= 120 ? (w / 60) + ' min' : w + ' s'}`;
}

function exportChart() {
  const name = `IAMGR_${tripId}_t${fmtTime(idx).replace(':', 'm')}s.png`;
  const prevDpr = speedChart.options.devicePixelRatio;
  speedChart.options.devicePixelRatio = 3;
  speedChart.options.plugins.title.display = true;
  speedChart.options.plugins.title.text = `Radar de Condução · Viagem ${tripId} (Veículo ${P.trips.find(t => t.id === tripId).vehicle}) · ${fmtTime(idx)} · ${T.utc[idx]} UTC`;
  speedChart.resize(); speedChart.update('none');
  const url = speedChart.canvas.toDataURL('image/png');
  speedChart.options.devicePixelRatio = prevDpr;
  speedChart.options.plugins.title.display = false;
  speedChart.resize(); speedChart.update('none');
  const a = document.createElement('a'); a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  return { name, bytes: url.length };
}

document.getElementById('downloadBtn').onclick = exportChart;
document.getElementById('winSelect').onchange = () => updateChart(idx);
document.getElementById('zoomIn').onclick = () => { if (HAS_ZOOM) { pauseForZoom(); speedChart.zoom(1.4); } };
document.getElementById('zoomOut').onclick = () => { if (HAS_ZOOM) { pauseForZoom(); speedChart.zoom(0.7); } };
document.getElementById('zoomReset').onclick = () => { if (HAS_ZOOM) speedChart.resetZoom(); };

// ---------------- Estado global ----------------
let T = null, tripId = null, idx = 0, timer = null, verdictShown = false;
let playMs = 200;
let showTechMetrics = false;
let feed = [], lastFire = {};

const N = () => T.spd.length;
const predAt = (run, i) => T.pred[run][i];
const residAt = (run, i) => { const p = T.pred[run][i]; return p == null ? null : T.spd[i] - p; };
function ensAt(i) { const ps = MODELS.map(m => T.pred[m.run][i]).filter(p => p != null); return ps.length ? mean(ps) : null; }
function ensResid(i) { const e = ensAt(i); return e == null ? null : T.spd[i] - e; }
const trailColor = i => DRIVE[driveState(i)].color;

const CAR_SVG = `<svg width="26" height="26" viewBox="0 0 28 28" aria-hidden="true">
  <circle cx="14" cy="14" r="12" fill="rgba(15,23,42,0.82)" stroke="#38bdf8" stroke-width="2"/>
  <path d="M14 5.5 L20.5 19.5 L14 16.5 L7.5 19.5 Z" fill="#f8fafc"/>
</svg>`;

function loadTrip(tid) {
  stopPlay();
  tripId = tid; T = TRIPS[tid]; idx = 0; verdictShown = false;
  tripSelect.value = tid;
  const sc = document.getElementById('scrubber'); sc.max = N() - 1; sc.value = 0;
  fullTrackLayer.clearLayers(); trailLayer.clearLayers();
  if (carMarker) map.removeLayer(carMarker);
  const ll = T.lat.map((la, k) => [la, T.lon[k]]);
  L.polyline(ll, { color: '#64748b', weight: 4, opacity: 0.45, dashArray: '6 6' }).addTo(fullTrackLayer);
  map.fitBounds(ll, { padding: [36, 36] });
  carMarker = L.marker(ll[0], {
    icon: L.divIcon({
      className: '',
      html: `<div id="carArrow" class="car-wrap">${CAR_SVG}</div>`,
      iconSize: [30, 30],
      iconAnchor: [15, 15]
    })
  }).addTo(map);
  feed = []; lastFire = {}; renderFeed();
  anLoadTrip();
  renderFrame(0, true);
}

function rebuildTrail(i) {
  trailLayer.clearLayers();
  let seg = [[T.lat[0], T.lon[0]]], col = null;
  for (let k = 1; k <= i; k++) {
    const c = trailColor(k);
    if (c !== col) {
      if (seg.length > 1) L.polyline(seg, { color: col, weight: 5.5, opacity: 0.95 }).addTo(trailLayer);
      seg = [[T.lat[k - 1], T.lon[k - 1]]]; col = c;
    }
    seg.push([T.lat[k], T.lon[k]]);
  }
  if (seg.length > 1) L.polyline(seg, { color: col, weight: 5.5, opacity: 0.95 }).addTo(trailLayer);
}

function renderFrame(i, rebuild = false) {
  const lat = T.lat[i], lon = T.lon[i], real = T.spd[i];
  carMarker.setLatLng([lat, lon]);
  const arrow = document.getElementById('carArrow');
  if (arrow) arrow.style.transform = `rotate(${T.hd[i]}deg)`;
  if (i % 5 === 0) map.panTo([lat, lon], { animate: true, duration: 0.2 });

  if (rebuild) rebuildTrail(i);
  else if (i > 0) L.polyline([[T.lat[i - 1], T.lon[i - 1]], [lat, lon]], { color: trailColor(i), weight: 5.5, opacity: 0.95 }).addTo(trailLayer);

  document.getElementById('timeLabel').textContent = `${fmtTime(i)} / ${fmtTime(N() - 1)}`;
  document.getElementById('scrubber').value = i;

  // Velocidade real + estado da condução
  document.getElementById('valReal').textContent = real.toFixed(1);
  document.getElementById('subObs').textContent = T.obs[i] === 1 ? 'Medição direta do GPS' : 'Posição estimada entre leituras GPS';

  const ds = DRIVE[driveState(i)];
  document.getElementById('driveText').textContent = ds.label;
  document.getElementById('driveDot').style.background = ds.color;
  document.getElementById('driveState').style.borderColor = ds.color;
  document.getElementById('accelCard').style.borderLeftColor = ds.color;

  // Comparação limpa dos 6 modelos
  let bestI = -1, bestErr = Infinity;
  MODELS.forEach((m, k) => {
    const p = predAt(m.run, i);
    const pvEl = document.getElementById('pv' + k);
    const rsEl = document.getElementById('rs' + k);
    const cardEl = document.getElementById('card' + k);
    if (p == null) {
      pvEl.textContent = '—';
      rsEl.textContent = 'Sem previsão ainda';
      rsEl.className = 'm-diff';
      cardEl.title = `${m.label}: sem janela de previsão ativa neste segundo.`;
      return;
    }
    const diff = p - real; // positivo = modelo esperava mais rápido; negativo = esperava mais devagar
    const absErr = Math.abs(diff);
    pvEl.textContent = `${p.toFixed(1)} km/h`;
    if (absErr < 0.5) {
      rsEl.textContent = `Quase exato (${absErr.toFixed(1)} km/h)`;
      rsEl.className = 'm-diff close';
    } else if (diff > 0) {
      rsEl.textContent = `+${absErr.toFixed(1)} km/h acima`;
      rsEl.className = 'm-diff' + (absErr >= 6 ? ' far' : absErr >= 3 ? ' warn' : '');
    } else {
      rsEl.textContent = `−${absErr.toFixed(1)} km/h abaixo`;
      rsEl.className = 'm-diff' + (absErr >= 6 ? ' far' : absErr >= 3 ? ' warn' : '');
    }
    cardEl.title = `Diferença de previsão: o modelo ${m.label} esperava ${p.toFixed(1)} km/h e o carro está a ${real.toFixed(1)} km/h.`;
    if (absErr < bestErr) { bestErr = absErr; bestI = k; }
  });
  MODELS.forEach((_, k) => document.getElementById('card' + k).classList.toggle('best', k === bestI));

  const closestEl = document.getElementById('closestNote');
  if (bestI >= 0) {
    closestEl.innerHTML = `Mais próximo: <b>${esc(MODELS[bestI].label)}</b> (dif. ${bestErr.toFixed(1)} km/h)`;
  } else {
    closestEl.textContent = 'A aguardar janela de previsão…';
  }

  // Banner de estado em linguagem clara e direta
  const ens = ensAt(i), ar = ensResid(i);
  const banner = document.getElementById('statusBanner');
  const iconEl = document.getElementById('statusIcon');
  const titleEl = document.getElementById('statusTitle');
  const descEl = document.getElementById('statusDesc');

  if (ens == null || ar == null) {
    banner.className = 'status-card neutral';
    iconEl.textContent = '⏱️';
    titleEl.textContent = 'A aguardar previsão dos modelos';
    descEl.textContent = 'No início ou fim de um trecho, os modelos ainda precisam de alguns segundos de histórico para prever.';
  } else {
    const gap = Math.abs(ar).toFixed(0);
    const expTxt = `${ens.toFixed(0)} km/h`;
    const realTxt = `${real.toFixed(0)} km/h`;
    if (ar <= -6) {
      banner.className = 'status-card danger';
      iconEl.textContent = '🛑';
      titleEl.textContent = 'Travagem ou abrandamento inesperado';
      descEl.textContent = `Diferença de previsão: os modelos esperavam ${expTxt}, mas o carro está a ${realTxt} (${gap} km/h mais devagar).`;
    } else if (ar >= 6) {
      banner.className = 'status-card warn';
      iconEl.textContent = '⚡';
      titleEl.textContent = 'Aceleração acima do esperado';
      descEl.textContent = `Diferença de previsão: os modelos esperavam ${expTxt}, mas o carro está a ${realTxt} (${gap} km/h mais rápido).`;
    } else if (Math.abs(ar) >= 3) {
      banner.className = 'status-card warn';
      iconEl.textContent = '⚠️';
      titleEl.textContent = 'Ligeiro desvio em relação ao previsto';
      descEl.textContent = `Diferença de previsão: os modelos esperavam ${expTxt} e o carro está a ${realTxt} (diferença de ${gap} km/h).`;
    } else {
      banner.className = 'status-card';
      iconEl.textContent = '✅';
      titleEl.textContent = 'Condução dentro do esperado';
      descEl.textContent = `Previsão alinhada: os modelos esperavam ${expTxt} e o carro está a ${realTxt}.`;
    }
  }

  // Detalhes técnicos (recolhíveis)
  document.getElementById('valAccel').textContent = `${sgn(T.acc[i])} m/s²`;
  document.getElementById('subG').textContent = `IMU: ${T.ax[i]} / ${T.ay[i]} / ${T.az[i]} mG`;
  document.getElementById('valYaw').textContent = `${T.yaw[i].toFixed(1)} °/s`;
  document.getElementById('subYawRad').textContent = `${(T.yaw[i] * Math.PI / 180).toFixed(3)} rad/s`;
  document.getElementById('valHead').textContent = `${Math.round(T.hd[i])}°`;
  document.getElementById('subUtc').textContent = `${T.utc[i]} UTC · célula ${T.cell[i]}`;

  updateChart(i);
  copilot(i, rebuild);
  anFrame(i);

  if (i >= N() - 1 && !verdictShown) { verdictShown = true; stopPlay(); openAnalytics('race'); }
}

// ---------------- Co-piloto (frases curtas, diretas e humanas, 100% offline) ----------------
function push(i, key, level, text, hyp, cooldown = 25) {
  if (lastFire[key] != null && i - lastFire[key] < cooldown && i >= lastFire[key]) return;
  lastFire[key] = i;
  feed.unshift({ i, level, text, hyp });
  feed = feed.slice(0, 40);
  renderFeed();
}

function renderFeed() {
  document.getElementById('feed').innerHTML = feed.length
    ? feed.map(f =>
      `<li class="${f.level}"><span class="t">${fmtTime(f.i)}</span>${f.level === 'critical' ? '🛑' : f.level === 'warning' ? '⚠️' : 'ℹ️'} ${esc(f.text)}` +
      (f.hyp ? `<span class="hyp">Possível causa: ${esc(f.hyp)}</span>` : '') + '</li>').join('')
    : '<li class="info"><span class="t">—</span>Tudo tranquilo até agora — sem eventos fora do normal.</li>';
}

function context(i) {
  const a30 = Math.max(0, i - 29), a12 = Math.max(0, i - 11), a60 = Math.max(0, i - 59);
  const sp30 = T.spd.slice(a30, i + 1);
  const hab30 = T.hab.slice(a30, i + 1).filter(x => x != null);
  const cur = mean(sp30), habM = hab30.length >= 15 ? mean(hab30) : null;
  const ens = [];
  for (let k = a12; k <= i; k++) { const e = ensAt(k); ens.push(e == null ? null : T.spd[k] - e); }
  const mae60 = MODELS.map(m => {
    const r = [];
    for (let k = a60; k <= i; k++) { const x = residAt(m.run, k); if (x != null) r.push(Math.abs(x)); }
    return { m, mae: r.length ? mean(r) : null };
  }).filter(x => x.mae != null).sort((x, y) => x.mae - y.mae);
  const preds = MODELS.map(m => predAt(m.run, i)).filter(p => p != null);
  return {
    cur, std30: std(sp30), habM, habn: T.habn[i], ens, a12, mae60,
    spread: preds.length > 1 ? Math.max(...preds) - Math.min(...preds) : 0,
    veh: P.trips.find(t => t.id === tripId).vehicle
  };
}

function copilot(i, jumped) {
  if (jumped) { feed = []; lastFire = {}; renderFeed(); }
  const c = context(i), real = T.spd[i];

  // Alertas contextuais em linguagem simples
  if (c.habM != null && i >= 30) {
    const ratio = c.cur / c.habM;
    if (c.habM >= 90 && ratio < 0.75 && c.cur > 15) {
      const hyp = c.std30 > 8
        ? 'trânsito lento em pára-arranca, obras ou acidente mais à frente'
        : 'chuva, piso escorregadio, menor visibilidade ou condução mais cautelosa';
      push(i, 'slow_fast', 'warning',
        `O carro reduziu bastante nesta via rápida: segue a ~${c.cur.toFixed(0)} km/h quando o habitual aqui é ~${c.habM.toFixed(0)} km/h.`,
        hyp, 45);
    } else if (c.habM >= 30 && ratio < 0.6 && c.cur > 5) {
      push(i, 'slow_urban', 'info',
        `Ritmo muito mais lento do que o habitual neste trecho (~${c.cur.toFixed(0)} km/h em vez de ~${c.habM.toFixed(0)} km/h).`,
        c.std30 > 6 ? 'trânsito denso ou semáforos fechados' : 'procura de estacionamento, peões ou piso irregular', 45);
    } else if (ratio > 1.2 && c.cur - c.habM > 12) {
      push(i, 'fast', 'warning',
        `O carro vai claramente mais rápido do que o habitual neste trecho (~${c.cur.toFixed(0)} km/h vs ~${c.habM.toFixed(0)} km/h).`,
        'estrada invulgarmente livre ou condução mais apressada', 45);
    }
  }

  if (T.ovs[i] === 1) {
    push(i, 'ovs', 'warning', `Registo de excesso de velocidade neste instante (${real.toFixed(0)} km/h).`, null, 30);
  }

  const lastRes = c.ens.filter(x => x != null);
  const minRes = lastRes.length ? Math.min(...lastRes) : 0;
  const accW = T.acc.slice(c.a12, i + 1), yawW = T.yaw.slice(c.a12, i + 1).map(Math.abs), spW = T.spd.slice(c.a12, i + 1);
  const minAcc = Math.min(...accW), maxYaw = Math.max(...yawW), sMin = Math.min(...spW), s0 = spW[0];
  if (minRes <= -6 && minAcc <= -1.2) {
    let what, hyp;
    if (maxYaw >= 8) {
      what = 'Travagem inesperada ao entrar numa curva ou rotunda';
      hyp = 'rotunda ou curva apertada';
    } else if (sMin < 5) {
      what = 'Travagem até parar que os modelos não conseguiram prever';
      hyp = 'semáforo vermelho, sinal STOP, passadeira ou fila parada';
    } else if (s0 - sMin > 8 && real - sMin > 5) {
      what = 'Abrandamento rápido seguido de retoma de velocidade';
      hyp = 'lomba, passadeira elevada, buraco ou cedência de passagem';
    } else {
      what = 'Travagem inesperada';
      hyp = 'trânsito à frente a abrandar, obstáculo ou mudança de faixa';
    }
    push(i, 'brake', 'critical',
      `${what} (${Math.abs(minRes).toFixed(0)} km/h abaixo do que os modelos esperavam).`,
      hyp, 20);
  }

  if (c.spread >= 8) {
    push(i, 'spread', 'info',
      `Os modelos não concordam entre si agora (diferença de ${c.spread.toFixed(0)} km/h entre previsões).`,
      'momento menos previsível, como aproximação a um cruzamento ou início de manobra', 30);
  }

  // Narrativa curta, direta e humana sobre o instante atual
  const roadZone = real < 50 ? 'ritmo urbano' : real <= 90 ? 'ritmo de estrada nacional' : 'ritmo de autoestrada';
  let line1 = '';
  if (real < STOP_KMH) {
    line1 = `O <b>Veículo ${esc(c.veh)}</b> está praticamente parado neste momento.`;
  } else if (c.habM != null) {
    const ratio = c.cur / c.habM;
    if (real < c.habM * 0.65 && c.habM - real >= 10) {
      line1 = `O carro reduziu bastante em relação ao habitual neste trecho (${real.toFixed(0)} km/h agora face aos ~${c.habM.toFixed(0)} km/h normais) — pode ser trânsito ou travagem.`;
    } else if (ratio < 0.78) {
      line1 = `O carro segue bem mais devagar do que o habitual neste trecho (~${c.cur.toFixed(0)} km/h em vez de ~${c.habM.toFixed(0)} km/h) — pode ser trânsito ou abrandamento.`;
    } else if (ratio < 0.92) {
      line1 = `O <b>Veículo ${esc(c.veh)}</b> segue um pouco mais devagar do que o costume aqui (~${c.cur.toFixed(0)} vs ~${c.habM.toFixed(0)} km/h).`;
    } else if (ratio > 1.18 && c.cur - c.habM > 10) {
      line1 = `O carro segue claramente mais rápido do que o habitual neste trecho (~${c.cur.toFixed(0)} vs ~${c.habM.toFixed(0)} km/h).`;
    } else {
      line1 = `O <b>Veículo ${esc(c.veh)}</b> segue a <b>${real.toFixed(0)} km/h</b>, num ritmo semelhante ao habitual neste trecho (~${c.habM.toFixed(0)} km/h).`;
    }
  } else {
    const stability = c.std30 > 8 ? 'com várias mudanças de velocidade' : 'de forma estável';
    line1 = `O <b>Veículo ${esc(c.veh)}</b> segue a <b>${real.toFixed(0)} km/h</b> (${roadZone}), ${stability}.`;
  }

  const best = c.mae60[0];
  let line2 = '';
  if (best) {
    line2 = ` No último minuto, o modelo <b>${esc(best.m.label)}</b> foi o mais certeiro (erro médio de ${best.mae.toFixed(1)} km/h)` +
      (c.mae60[1] ? `, logo à frente do <b>${esc(c.mae60[1].m.label)}</b> (${c.mae60[1].mae.toFixed(1)} km/h).` : '.');
  }

  document.getElementById('narrative').innerHTML = line1 + line2;
}

// ---------------- Rankings & Veredito (Modal dedicado) ----------------
const bestBy = key => MODELS.filter(m => m.stats[key]).reduce((a, b) => (a && a.stats[key].mae <= b.stats[key].mae ? a : b), null);
const BEST = { all: bestBy('all'), urb: bestBy('urb'), nac: bestBy('nac'), ae: bestBy('ae') };

const stackBar = pct => `<div class="stack" title="${REG.map(r => `${r.label}: ${pct[r.key].toFixed(1)}%`).join(' · ')}">` +
  REG.map(r => `<span style="width:${pct[r.key]}%;background:${REG_COLOR[r.key]}"></span>`).join('') + '</div>';

const regLegend = () => `<div class="legend-inline">${REG.map(r => `<span>${sw(REG_COLOR[r.key])}${r.label} (${r.range})</span>`).join('')}</div>`;

function badgesStrip() {
  const card = (title, m, key, subtitle) => {
    if (!m) return '';
    return `<div class="kpi gold">
      <div class="k">${title}</div>
      <div class="v">${sw(m.color)}${esc(m.label)}</div>
      <div class="s">Erro médio: <b>${m.stats[key].mae.toFixed(2)} km/h</b>${subtitle ? ` · ${subtitle}` : ''}</div>
    </div>`;
  };
  return `<div class="kpis">
    ${card('🏆 Melhor no Geral', BEST.all, 'all', 'todas as viagens')}
    ${card('🏙️ Melhor em Urbano', BEST.urb, 'urb', '< 50 km/h')}
    ${card('🛣️ Melhor em Nacional', BEST.nac, 'nac', '50–90 km/h')}
    ${card('⚡ Melhor em Autoestrada', BEST.ae, 'ae', '> 90 km/h')}
  </div>`;
}

function tabModels() {
  const counts = { urb: 0, nac: 0, ae: 0 };
  P.trips.forEach(t => counts[t.regime]++);
  const maxMae = Math.max(...MODELS.map(m => m.stats.all.mae));

  const cell = (m, key) => {
    const s = m.stats[key];
    if (!s) return '<td class="num muted">—</td>';
    const isBest = BEST[key] === m;
    const rmseHtml = showTechMetrics ? `<span class="sub-val">RMSE ${s.rmse.toFixed(2)}</span>` : '';
    return `<td class="num ${isBest ? 'best-cell' : ''}" title="Erro médio (MAE): ${s.mae.toFixed(3)} km/h · RMSE: ${s.rmse.toFixed(3)} km/h">` +
      `${isBest ? '★ ' : ''}${s.mae.toFixed(2)} km/h${rmseHtml}</td>`;
  };

  const badges = m => [
    m === BEST.all ? '🏆 Geral' : '',
    m === BEST.urb ? '🏙️ Urbano' : '',
    m === BEST.nac ? '🛣️ Nacional' : '',
    m === BEST.ae  ? '⚡ Autoestrada' : ''
  ].filter(Boolean).map(b => `<span class="badge">${b}</span>`).join('') || '<span class="muted">—</span>';

  return badgesStrip() +
    `<h3>
      <span>Comparação de precisão por tipo de via (erro médio em km/h)</span>
      <label class="toggle-tech"><input type="checkbox" id="techToggle" ${showTechMetrics ? 'checked' : ''}> Mostrar detalhe técnico (RMSE)</label>
    </h3>
    <div class="table-wrap"><table><thead>
      <tr>
        <th>Pos.</th>
        <th>Modelo</th>
        <th class="num">Erro Global</th>
        <th style="width:15%">Comparação</th>
        ${REG.map(r => `<th class="num">${regShort(r.key)}<br><span style="font-weight:400;color:#64748b">${r.range}</span></th>`).join('')}
        <th>Onde vence</th>
      </tr>
    </thead><tbody>` +
    MODELS.map((m, k) => {
      const tip = `${m.label} (${m.run})${m.team_mae != null ? ` · Referência oficial results.csv: ${m.team_mae.toFixed(3)} km/h` : ''}`;
      const barW = Math.round(100 * m.stats.all.mae / maxMae);
      return `<tr class="${k === 0 ? 'top' : ''}" title="${esc(tip)}">
        <td>${rankMedal(k)}</td>
        <td class="model-cell">${sw(m.color)} ${esc(m.label)}</td>
        ${cell(m, 'all')}
        <td><div class="bar-track"><div class="bar" style="width:${barW}%;background:${m.color}"></div></div></td>
        ${REG.map(r => cell(m, r.key)).join('')}
        <td>${badges(m)}</td>
      </tr>`;
    }).join('') +
    `</tbody></table></div>
    <p class="note">★ indica o modelo mais certeiro em cada coluna (menor erro médio). Quanto mais curta a barra, mais perto o modelo esteve da velocidade real.
      Distribuição das ${P.trips.length} viagens por tipo de via dominante: ${REG.map(r => `${regShort(r.key)} <b>${counts[r.key]}</b>`).join(' · ')}.
      Passe o rato sobre uma linha para consultar o valor de referência em <code>results.csv</code>.</p>`;
}

function tabDrive() {
  const V = Object.entries(P.vehicles).sort((a, b) => b[1].mean_moving - a[1].mean_moving);
  const fastest = V[0][0], slowest = V[V.length - 1][0];
  const byMean = [...P.trips].sort((a, b) => b.mean_moving - a.mean_moving);
  const peakTrip = byMean.reduce((a, b) => (b.max > a.max ? b : a));

  const tripRow = (t, k) => `<tr class="click" data-trip="${esc(t.id)}" title="Clique para ver a viagem ${esc(t.id)} no mapa">
    <td>${rankMedal(k)}</td>
    <td class="model-cell">${esc(t.id)}</td>
    <td>Veículo ${esc(t.vehicle)}</td>
    <td class="num"><b>${t.mean_moving.toFixed(0)}</b> km/h</td>
    <td class="num">${t.max.toFixed(0)} km/h</td>
    <td><span class="chip">${esc(regShort(t.regime))}</span></td>
    <td class="num">${fmtDur(t.n - 1)}</td>
  </tr>`;

  const tripTable = (rows, title) => `<div>
    <h3><span>${title}</span></h3>
    <div class="table-wrap"><table><thead>
      <tr><th>#</th><th>Viagem</th><th>Veículo</th><th class="num">Média</th><th class="num">Máx.</th><th>Via</th><th class="num">Duração</th></tr>
    </thead><tbody>${rows.map(tripRow).join('')}</tbody></table></div>
  </div>`;

  return `<div class="kpis">
      <div class="kpi gold">
        <div class="k">🏎️ Quem anda mais rápido</div>
        <div class="v">Veículo ${esc(fastest)}</div>
        <div class="s">Média em andamento: <b>${P.vehicles[fastest].mean_moving} km/h</b> · pico de ${P.vehicles[fastest].max.toFixed(0)} km/h</div>
      </div>
      <div class="kpi">
        <div class="k">🐢 Quem anda mais devagar</div>
        <div class="v">Veículo ${esc(slowest)}</div>
        <div class="s">Média em andamento: <b>${P.vehicles[slowest].mean_moving} km/h</b> · ${P.vehicles[slowest].pct.urb.toFixed(0)}% em cidade</div>
      </div>
      <div class="kpi clickable" data-trip="${esc(peakTrip.id)}" title="Clique para abrir esta viagem no mapa">
        <div class="k">⚡ Velocidade máxima registada</div>
        <div class="v">${peakTrip.max.toFixed(0)} km/h</div>
        <div class="s">Na viagem <b>${esc(peakTrip.id)}</b> (clique para abrir no mapa)</div>
      </div>
    </div>

    <h3><span>Perfil de condução por veículo</span></h3>
    <div class="table-wrap"><table><thead>
      <tr>
        <th>Pos.</th>
        <th>Veículo</th>
        <th class="num">Viagens</th>
        <th class="num">Tempo total</th>
        <th class="num">Média em andamento</th>
        <th class="num">Média com paragens</th>
        <th class="num">Máxima</th>
        <th class="num" title="Velocidade abaixo da qual o veículo circula 90% do tempo">Ritmo alto (P90)</th>
        <th>Onde circula mais</th>
      </tr>
    </thead><tbody>` +
    V.map(([v, s], k) => `<tr class="${k === 0 ? 'top' : ''}">
      <td>${rankMedal(k)}</td>
      <td class="model-cell">Veículo ${esc(v)}</td>
      <td class="num">${s.trips}</td>
      <td class="num">${s.hours} h</td>
      <td class="num"><b>${s.mean_moving.toFixed(1)} km/h</b></td>
      <td class="num">${s.mean.toFixed(1)} km/h</td>
      <td class="num">${s.max.toFixed(0)} km/h</td>
      <td class="num">${s.p90.toFixed(0)} km/h</td>
      <td>${stackBar(s.pct)}</td>
    </tr>`).join('') +
    `</tbody></table></div>
    ${regLegend()}
    <div class="two-col">
      ${tripTable(byMean.slice(0, 10), '🔥 Top 10 viagens mais rápidas')}
      ${tripTable([...byMean].reverse().slice(0, 10), '🐢 Top 10 viagens mais lentas')}
    </div>
    <p class="note">"Média em andamento" ignora os momentos em que o carro esteve parado (≤ 5 km/h). Clique em qualquer viagem das tabelas para a abrir imediatamente no mapa.</p>`;
}

function tabRace() {
  const t = P.trips.find(x => x.id === tripId), met = T.metrics;
  const rows = MODELS.filter(m => met[m.run]).map(m => ({ m, ...met[m.run] })).sort((a, b) => a.mae - b.mae);
  const rank = [...P.trips].sort((a, b) => b.mean_moving - a.mean_moving).findIndex(x => x.id === tripId) + 1;

  let html = '';
  if (rows.length) {
    const win = rows[0], runnerUp = rows[1];
    const cmpGlobal = win.mae < win.m.stats.all.mae ? 'melhor do que' : 'acima de';
    const marginTxt = runnerUp
      ? ` e <b>${(runnerUp.mae - win.mae).toFixed(2)} km/h</b> mais próximo do que o 2.º lugar (${esc(runnerUp.m.label)})`
      : '';
    html += `<div class="winner">
      <div class="big">🏆</div>
      <div>
        <div class="eyebrow">Veredito final da viagem ${esc(tripId)}</div>
        <div class="name">${sw(win.m.color)}${esc(win.m.label)} venceu esta corrida</div>
        <div class="verdict-text">Foi o modelo mais preciso nesta viagem, com um erro médio de <b>${win.mae.toFixed(2)} km/h</b> — ${cmpGlobal} a sua média global (${win.m.stats.all.mae.toFixed(2)} km/h)${marginTxt}.</div>
      </div>
    </div>`;
  }

  html += `<div class="kpis">
      <div class="kpi">
        <div class="k">Viagem atual</div>
        <div class="v">${esc(tripId)}</div>
        <div class="s">Veículo ${esc(t.vehicle)} · duração ${fmtDur(t.n - 1)}</div>
      </div>
      <div class="kpi">
        <div class="k">Ritmo desta viagem</div>
        <div class="v">${t.mean_moving.toFixed(0)} km/h</div>
        <div class="s">Média em andamento · máx. ${t.max.toFixed(0)} km/h · ${rank}.ª mais rápida de ${P.trips.length}</div>
      </div>
      <div class="kpi">
        <div class="k">Tipo de estrada dominante</div>
        <div class="v">${esc(regShort(t.regime))}</div>
        <div style="margin-top:8px">${stackBar(t.pct)}</div>
      </div>
    </div>`;

  if (!rows.length) {
    return html + '<p class="note">Não existem medições de GPS suficientes com previsão ativa nesta viagem para calcular o veredito.</p>';
  }

  const maxMae = Math.max(...rows.map(r => r.mae));
  html += `<h3>
      <span>Classificação completa nesta viagem</span>
      <label class="toggle-tech"><input type="checkbox" id="techToggle" ${showTechMetrics ? 'checked' : ''}> Mostrar detalhe técnico (RMSE)</label>
    </h3>
    <div class="table-wrap"><table><thead>
      <tr>
        <th>Pos.</th>
        <th>Modelo</th>
        <th class="num">Erro nesta viagem</th>
        <th style="width:18%">Comparação</th>
        ${REG.map(r => `<th class="num">${regShort(r.key)}</th>`).join('')}
        <th class="num">Média global</th>
        <th class="num">Amostras</th>
      </tr>
    </thead><tbody>` +
    rows.map((r, k) => {
      const barW = Math.round(100 * r.mae / maxMae);
      const rmseHtml = showTechMetrics ? `<span class="sub-val">RMSE ${r.rmse.toFixed(2)}</span>` : '';
      return `<tr class="${k === 0 ? 'top' : ''}">
        <td>${rankMedal(k)}</td>
        <td class="model-cell">${sw(r.m.color)} ${esc(r.m.label)}</td>
        <td class="num ${k === 0 ? 'best-cell' : ''}"><b>${r.mae.toFixed(2)} km/h</b>${rmseHtml}</td>
        <td><div class="bar-track"><div class="bar" style="width:${barW}%;background:${r.m.color}"></div></div></td>
        ${REG.map(g => `<td class="num ${r[g.key] == null ? 'muted' : ''}">${r[g.key] == null ? '—' : r[g.key].toFixed(2) + ' km/h'}</td>`).join('')}
        <td class="num">${r.m.stats.all.mae.toFixed(2)} km/h</td>
        <td class="num">${r.n.toLocaleString('pt-PT')}</td>
      </tr>`;
    }).join('') +
    `</tbody></table></div>
    <p class="note">Métricas calculadas sobre os pontos com medição direta de GPS nesta viagem. "—" indica menos de 20 segundos nesse tipo de via.</p>
    <h3><span>Em comparação com o ranking global (todas as viagens)</span></h3>
    ${badgesStrip()}`;
  return html;
}

let currentTab = 'models';
function renderTab(tab) {
  currentTab = tab;
  document.querySelectorAll('.tab').forEach(b => b.setAttribute('aria-selected', String(b.dataset.tab === tab)));
  const body = document.getElementById('anBody');
  body.setAttribute('aria-labelledby', 'tab-' + tab);
  body.innerHTML = tab === 'models' ? tabModels() : tab === 'drive' ? tabDrive() : tabRace();
  body.querySelectorAll('[data-trip]').forEach(el => {
    el.onclick = () => { closeModals(); loadTrip(el.dataset.trip); };
  });
  const toggle = body.querySelector('#techToggle');
  if (toggle) {
    toggle.onchange = e => { showTechMetrics = e.target.checked; renderTab(currentTab); };
  }
}

function openAnalytics(tab) {
  renderTab(tab || currentTab);
  document.getElementById('anModal').classList.add('open');
}
function closeModals() {
  document.querySelectorAll('.modal-bg.open').forEach(b => b.classList.remove('open'));
}

document.querySelectorAll('.tab').forEach(b => b.onclick = () => renderTab(b.dataset.tab));
document.querySelectorAll('.modal-bg').forEach(bg => bg.addEventListener('click', e => {
  if (e.target === bg || e.target.hasAttribute('data-close')) bg.classList.remove('open');
}));
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') closeModals();
  if (e.code === 'Space' && !['SELECT', 'INPUT', 'BUTTON'].includes(document.activeElement.tagName) && !document.querySelector('.modal-bg.open')) {
    e.preventDefault();
    timer ? stopPlay() : startPlay();
  }
});

// ---------------- Reprodução ----------------
function startPlay() {
  if (timer) return;
  if (idx >= N() - 1) { idx = 0; verdictShown = false; renderFrame(0, true); }
  if (pausedByZoom) pausedByZoom = false;
  const btn = document.getElementById('playBtn');
  btn.textContent = '⏸ Pause';
  btn.classList.add('playing');
  timer = setInterval(() => {
    if (idx >= N() - 1) { stopPlay(); return; }
    idx++; renderFrame(idx);
  }, playMs);
}

function stopPlay() {
  clearInterval(timer);
  timer = null;
  const btn = document.getElementById('playBtn');
  btn.textContent = '▶ Start';
  btn.classList.remove('playing');
}

document.getElementById('playBtn').onclick = () => timer ? stopPlay() : startPlay();

document.querySelectorAll('.speed-opt').forEach(btn => {
  btn.onclick = () => {
    playMs = parseInt(btn.dataset.ms, 10);
    document.querySelectorAll('.speed-opt').forEach(b => {
      const on = b === btn;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', String(on));
    });
    if (timer) { stopPlay(); startPlay(); }
  };
});

tripSelect.onchange = e => loadTrip(e.target.value);
document.getElementById('scrubber').oninput = e => {
  stopPlay();
  idx = parseInt(e.target.value, 10);
  if (idx < N() - 1) verdictShown = false;
  renderFrame(idx, true);
};
document.getElementById('verdictBtn').onclick = () => openAnalytics('race');
document.getElementById('analyticsBtn').onclick = () => openAnalytics('models');

// =====================================================================================
// ---------------- Monitor de Anomalias: Detetor Neural Próprio da Equipa + Avaliação Contextual Externa ----------------
// =====================================================================================
const AN = P.an, AN_META = AN.meta, GN = AN_META.groups;
const SEV = ['Normal', 'Atenção', 'Anomalia'];
const SEV_COLOR = ['#10b981', '#f59e0b', '#ef4444'];
const sevOf = s => s >= AN_META.thr_anom ? 2 : s >= AN_META.thr_att ? 1 : 0;
const sevIdx = name => Math.max(0, SEV.indexOf(name));
const GROUP_TXT = [
  'a velocidade está fora do que este veículo costuma fazer',
  'acelerações ou travagens invulgares para este veículo',
  'mudanças de tipo de via pouco habituais',
  'ritmo diferente do habitual neste troço',
  'os 6 modelos estão a errar mais do que o costume (condução difícil de prever)',
];
const STYLE_TXT = { contido: 'ritmo mais contido', habitual: 'ritmo habitual', 'rápido': 'ritmo mais rápido' };
const anMarkers = L.layerGroup().addTo(map);
let anPrevSev = 0, anStripBase = null;

const anTrip = () => AN.trips[tripId] || null;
const tripVehicle = () => P.trips.find(t => t.id === tripId).vehicle;
const setSevPill = (el, k, txt) => { el.className = el.className.replace(/\bs[012]\b/g, '').trim() + ' s' + k; el.textContent = txt || SEV[k]; };

function seekTo(i) {
  stopPlay();
  idx = Math.max(0, Math.min(N() - 1, i));
  if (idx < N() - 1) verdictShown = false;
  renderFrame(idx, true);
}

// Markdown mínimo e seguro (escapa tudo; reconhece apenas títulos, **negrito** e listas).
function miniMd(s) {
  const lines = esc(s).split('\n');
  let html = '', inList = false;
  for (const ln of lines) {
    const t = ln.trim();
    const li = /^[-*•]\s+(.*)$/.exec(t) || /^\d+[.)]\s+(.*)$/.exec(t);
    if (li) { if (!inList) { html += '<ul>'; inList = true; } html += `<li>${li[1]}</li>`; continue; }
    if (inList) { html += '</ul>'; inList = false; }
    const h = /^#{1,4}\s+(.*)$/.exec(t);
    if (h) html += `<h4>${h[1]}</h4>`; else if (t) html += `<p>${t}</p>`;
  }
  if (inList) html += '</ul>';
  return html.replace(/\*\*(.+?)\*\*/g, '<b>$1</b>');
}

// ---------- Carregar viagem ----------
function anLoadTrip() {
  anMarkers.clearLayers();
  anPrevSev = 0;
  const a = anTrip();
  (a && a.episodes || []).forEach(e => {
    L.circleMarker([e.lat, e.lon], { radius: 8, color: '#ffffff', weight: 2, fillColor: SEV_COLOR[2], fillOpacity: 0.95 })
      .bindTooltip(`Anomalia ${e.peak}% · ${GN[e.group]} · ${fmtTime(e.ipeak)}`)
      .on('click', () => { seekTo(e.ipeak); showPane('anom'); })
      .addTo(anMarkers);
  });
  const k = a ? sevIdx(a.sev) : 0;
  setSevPill(document.getElementById('anTabBadge'), k, a ? `${a.score}%` : '—');
  anRenderTrip(); anRenderEpisodes(); anRenderContext(); anRenderAbout();
  anStripBase = null; anDrawStrip(idx);
}

// ---------- "Agora" (atualizado a cada segundo) ----------
function anFrame(i) {
  if (!T.an) return;
  const s = T.an[i], k = sevOf(s), g = T.ag[i];
  document.getElementById('anNowScore').innerHTML = `${s}<small>%</small>`;
  const bar = document.getElementById('anNowBar');
  bar.style.width = `${Math.max(2, s)}%`;
  bar.style.background = SEV_COLOR[k];
  setSevPill(document.getElementById('anNowSev'), k);
  const v = T.spd[i], hab = T.hab[i];
  const habTxt = hab != null && v > 5 ? ` O habitual do veículo neste troço é <b>~${Math.round(hab)} km/h</b>; agora segue a <b>${Math.round(v)} km/h</b>.` : '';
  document.getElementById('anNowText').innerHTML = k === 0
    ? `Condução dentro do habitual do veículo ${esc(tripVehicle())}.${habTxt}`
    : `<b>${k === 2 ? 'Fora do normal' : 'A vigiar'}:</b> ${esc(GROUP_TXT[g])}.${habTxt}`;
  if (k === 2 && anPrevSev < 2) {
    push(i, 'an_anom', 'critical', `Detetor neural: comportamento invulgar para o veículo (${s}%) — ${GN[g].toLowerCase()}.`,
      'ver o Monitor de Anomalias para o contexto (tempo, via, condutor/veículo)', 60);
  }
  anPrevSev = k;
  if (!document.getElementById('pane-anom').hidden) anDrawStrip(i);
}

// ---------- Esta viagem ----------
function anRenderTrip() {
  const a = anTrip(), body = document.getElementById('anTripBody');
  if (!a) { body.innerHTML = '<p class="an-explain">Sem dados suficientes do detetor para esta viagem.</p>'; return; }
  const k = sevIdx(a.sev), sh = a.share, style = P.inv.style[tripId];
  setSevPill(document.getElementById('anTripSev'), k);
  const verdict = k === 0 ? 'Viagem dentro do padrão habitual do veículo.'
    : k === 1 ? 'Viagem com momentos fora do habitual — vale a pena rever.'
    : 'Viagem claramente fora do padrão habitual do veículo.';
  body.innerHTML = `
    <div class="trip-kpis">
      <div class="trip-kpi"><div class="k" title="Comparada com as outras viagens do mesmo veículo">Viagem</div><div class="v" style="color:${SEV_COLOR[k]}">${a.score}%</div></div>
      <div class="trip-kpi"><div class="k" title="Score mais alto num instante">Pico</div><div class="v">${a.peak}%</div></div>
      <div class="trip-kpi"><div class="k" title="Face ao habitual do veículo">Estilo</div><div class="v" style="font-size:15px">${esc(STYLE_TXT[style] || '—')}</div></div>
    </div>
    <div class="an-explain">${verdict} <span class="muted">O score da viagem compara-a com as outras viagens do mesmo veículo; o pico é o instante mais invulgar.</span></div>
    <div class="share-bar" title="Percentagem do tempo">${[0, 1, 2].map(j => `<span style="width:${sh[SEV[j]]}%;background:${SEV_COLOR[j]}"></span>`).join('')}</div>
    <div class="share-legend">${[0, 1, 2].map(j => `<span><i style="background:${SEV_COLOR[j]}"></i>${SEV[j]} ${sh[SEV[j]].toFixed(1)}%</span>`).join('')}</div>`;
}

function anRenderEpisodes() {
  const a = anTrip(), ul = document.getElementById('anEpisodes');
  const eps = a && a.episodes || [];
  document.getElementById('anEpCount').textContent = eps.length ? `${eps.length} detetado${eps.length > 1 ? 's' : ''}` : '';
  ul.innerHTML = eps.length ? eps.map(e => {
    const hab = e.hab != null ? ` · habitual ~${Math.round(e.hab)}` : '';
    return `<li data-i="${e.ipeak}" title="Saltar para este momento">
      <span class="ep-time">${fmtTime(e.i0)}</span>
      <span>${esc(GN[e.group])}<br><span class="muted">${e.i1 - e.i0 + 1} s · ${regShort(e.regime)} · ${Math.round(e.spd)} km/h${hab}</span></span>
      <span class="ep-peak">${e.peak}%</span></li>`;
  }).join('') : '<li class="empty">Nenhum episódio de anomalia nesta viagem.</li>';
  ul.querySelectorAll('li[data-i]').forEach(li => li.onclick = () => seekTo(parseInt(li.dataset.i, 10)));
}

function anRenderContext() {
  const a = anTrip(), box = document.getElementById('anContext'), mode = document.getElementById('anCtxMode');
  const c = a && a.context;
  if (!c) {
    mode.textContent = '';
    box.innerHTML = '<p class="an-explain">Sem alertas do detetor nesta viagem — não é necessária avaliação de contexto.</p>';
    return;
  }
  mode.textContent = c.fonte === 'externa' ? 'Pré-calculada' : 'Modo local';
  const m = c.meteo, v = c.via, p = c.parecer;
  const meteoTxt = esc(m.summary) + (m.ok && m.peak_hour ? `<br><span class="muted">Na hora do pico (${esc(m.peak_hour.h)}): ${esc(m.peak_hour.condition)}, ${m.peak_hour.temp} °C.</span>` : '');
  const viaTxt = `<b>Oficial:</b> ${esc(v.official.text)}.` + (v.osm && v.osm.ok ? `<br><span class="muted">${esc(v.osm.summary)}</span>` : '');
  const concl = p.texto_md
    ? `<div class="ctx-md">${miniMd(p.texto_md)}</div>`
    : `<b>${esc(p.titulo)}.</b> ${esc(p.texto)}` +
      (p.verificar && p.verificar.length ? `<ul class="check-list">${p.verificar.map(x => `<li>${esc(x)}</li>`).join('')}</ul>` : '');
  box.innerHTML = `<div class="ctx-rows">
    <div class="ctx-row"><span class="ctx-ico">🌦️</span><div><div class="ctx-k">1 · Tempo na hora e local</div>${meteoTxt}</div></div>
    <div class="ctx-row"><span class="ctx-ico">🛣️</span><div><div class="ctx-k">2 · Via e buracos</div>${viaTxt}</div></div>
    <div class="ctx-row"><span class="ctx-ico">🧭</span><div><div class="ctx-k">3 · Conclusão</div>${concl}</div></div>
  </div>`;
}

function anRenderAbout() {
  const M = AN_META;
  const rows = Object.entries(M.vehicles).map(([v, x]) =>
    `<tr><td class="model-cell">${esc(v)}</td><td class="num">${x.trips}</td><td class="num">${x.windows_final.toLocaleString('pt-PT')}</td><td class="num">${x.params.toLocaleString('pt-PT')}</td><td class="num">${x.loss_final}</td></tr>`).join('');
  document.getElementById('anAbout').innerHTML = `
    <p><b>Modelo:</b> ${esc(M.architecture)}, treinado em PyTorch, um por veículo, com janelas de ${M.window_s} s
    (velocidade, aceleração, tipo de via, desvio face ao habitual no troço e erro dos 6 modelos de previsão).</p>
    <p><b>Como lê:</b> quanto pior o modelo consegue "reconstruir" a condução, mais invulgar ela é para aquele veículo.
    Os scores de cada viagem vêm de um modelo que <b>não</b> a viu no treino (validação cruzada em ${M.k_folds} partes por viagem).</p>
    <p><b>Escala:</b> Normal &lt; ${M.thr_att}% · Atenção ${M.thr_att}–${M.thr_anom}% · Anomalia ≥ ${M.thr_anom}%.</p>
    <div class="table-wrap"><table><thead><tr><th>Veículo</th><th class="num">Viagens</th><th class="num">Janelas</th><th class="num">Parâmetros</th><th class="num">Perda final</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

// ---------- Faixa temporal do score (canvas) ----------
function anDrawStrip(i) {
  const cv = document.getElementById('anStrip');
  if (!T || !T.an || !cv.clientWidth) return;
  const dpr = window.devicePixelRatio || 1, W = Math.round(cv.clientWidth * dpr), H = Math.round(56 * dpr);
  if (!anStripBase || anStripBase.width !== W) {
    const off = document.createElement('canvas'); off.width = W; off.height = H;
    const c = off.getContext('2d'), n = T.an.length;
    c.strokeStyle = 'rgba(148,163,184,0.25)'; c.lineWidth = 1;
    [AN_META.thr_att, AN_META.thr_anom].forEach(t => { const y = H - (t / 100) * (H - 4); c.beginPath(); c.moveTo(0, y); c.lineTo(W, y); c.stroke(); });
    for (let x = 0; x < W; x++) {
      const a = Math.floor(x / W * n), b = Math.max(a + 1, Math.floor((x + 1) / W * n));
      let m = 0; for (let k = a; k < b && k < n; k++) m = Math.max(m, T.an[k]);
      c.fillStyle = SEV_COLOR[sevOf(m)];
      const h = Math.max(1, (m / 100) * (H - 4));
      c.fillRect(x, H - h, 1, h);
    }
    anStripBase = off;
    cv.width = W; cv.height = H;
  }
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(anStripBase, 0, 0);
  const x = (i / Math.max(1, T.an.length - 1)) * W;
  ctx.fillStyle = '#f8fafc'; ctx.fillRect(Math.round(x) - dpr, 0, 2 * dpr, H);
}
document.getElementById('anStrip').addEventListener('click', e => {
  const r = e.currentTarget.getBoundingClientRect();
  seekTo(Math.round((e.clientX - r.left) / r.width * (N() - 1)));
});
window.addEventListener('resize', () => { anStripBase = null; anDrawStrip(idx); });

// ---------- Separadores do painel (2 Previsão · 3 Monitor) ----------
function showPane(name) {
  document.querySelectorAll('.hud-tab').forEach(b => b.setAttribute('aria-selected', String(b.dataset.pane === name)));
  document.getElementById('pane-pred').hidden = name !== 'pred';
  document.getElementById('pane-anom').hidden = name !== 'anom';
  if (name === 'pred') speedChart.resize();
  else { anStripBase = null; anDrawStrip(idx); }
}
document.querySelectorAll('.hud-tab').forEach(b => b.onclick = () => showPane(b.dataset.pane));

loadTrip(P.trips[0].id);
</script>
</body>
</html>
"""

html = (HTML.replace("__NMODELS__", str(len(MODELS)))
            .replace("__PAYLOAD__", js(payload))
            .replace("__TRIPS__", js(trips_data)))
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write(html)
print(f"Dashboard gerado: {OUT} — {len(trip_list)} viagens, {len(MODELS)} modelos, "
      f"{os.path.getsize(OUT) / 1e6:.1f} MB")
