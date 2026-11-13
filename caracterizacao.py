"""Figuras de caracterização dos dados para o relatório.

Usage: python -I caracterizacao.py --raw "<pasta com os CSV>" --processed data/processed/v1 --out figuras
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, ScalarFormatter  # noqa: E402

import preprocess  # noqa: E402
import segments  # noqa: E402

VEHICLES = ("V1", "V2")
COLORS = {"V1": "#2a78d6", "V2": "#eb6834"}
NEUTRAL = "#52514e"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SPEED_CMAP = LinearSegmentedColormap.from_list(
    "azul", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
LOCAL_TZ = "Europe/Lisbon"
DRIVING_KMH = 5.0
MAX_INTERVAL_S = 60
DECIMAL_COMMA = FuncFormatter(lambda val, _: f"{val:g}".replace(".", ","))

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
})


def figure(title, ncols=1, width=6.4, height=3.6):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), layout="constrained")
    fig.suptitle(title, fontsize=11, color=INK)
    return fig, axes


def save(fig, out, name):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(DECIMAL_COMMA)
    fig.savefig(out / name)
    plt.close(fig)
    print(f"  -> {out / name}")


def step_hist(ax, values_by_vehicle, bins, labels=None):
    """Per-vehicle histograms as shares of each vehicle's total, so V1 and V2 are comparable."""
    for v, values in values_by_vehicle.items():
        values = np.asarray(values, dtype=float)
        ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)),
                histtype="step", linewidth=2, color=COLORS[v], label=(labels or {}).get(v, v))
    ax.set_ylabel("Percentagem (%)")
    ax.legend()


def by_vehicle(df, col):
    return {v: df.loc[df["vehicle"] == v, col].to_numpy() for v in VEHICLES}


def raw_intervals(raw_dir):
    raw, _ = preprocess.load_raw(raw_dir)
    moving = (raw["satellites"] >= preprocess.MIN_SATELLITES) & (raw["speed_kmh"] > 0)
    same_vehicle = raw["vehicle"].eq(raw["vehicle"].shift())
    dt = raw["timestamp_ms"].diff() / 1000
    keep = same_vehicle & moving & moving.shift(fill_value=False) & (dt <= MAX_INTERVAL_S)
    return raw.loc[keep, ["vehicle"]].assign(dt_s=dt[keep])


def fig_intervals(intervals, out):
    print("1. Intervalo entre registos brutos em movimento (s)")
    fig, ax = figure("Intervalo entre registos consecutivos em movimento")
    values = by_vehicle(intervals, "dt_s")
    medians = {v: float(np.median(d)) for v, d in values.items()}
    step_hist(ax, values, bins=np.arange(0, MAX_INTERVAL_S + 1, 1),
              labels={v: f"{v} (mediana {m:.0f} s, tracejado)" for v, m in medians.items()})
    for v in VEHICLES:
        d = intervals.loc[intervals["vehicle"] == v, "dt_s"]
        med = medians[v]
        ax.axvline(med, color=COLORS[v], linestyle="--", linewidth=1)
        print(f"   {v}: n={len(d)}, mediana {med:.1f}, p90 {d.quantile(0.9):.1f}, "
              f"entre 1 e 8 s {d.between(1, 8).mean():.1%}")
    ax.set_xlabel("Intervalo entre registos (s)")
    ax.set_xlim(0, 30)
    save(fig, out, "amostragem_intervalos.png")


def fig_speed(series, out):
    print("2. Velocidade a 1 Hz (km/h)")
    fig, ax = figure("Distribuição da velocidade (série a 1 Hz)")
    top = np.ceil(series["speed_kmh"].max() / 5) * 5
    step_hist(ax, by_vehicle(series, "speed_kmh"), bins=np.arange(0, top + 5, 5))
    ax.set_xlabel("Velocidade (km/h)")
    for v in VEHICLES:
        s = series.loc[series["vehicle"] == v, "speed_kmh"]
        print(f"   {v}: n={len(s)}, mediana {s.median():.1f}, p90 {s.quantile(0.9):.1f}, "
              f"abaixo de 1 km/h {(s < 1).mean():.1%}")
    save(fig, out, "velocidade_distribuicao.png")


def fig_hours(series, out):
    print(f"3. Horas de condução (>= {DRIVING_KMH:.0f} km/h) por hora local")
    driving = series[series["speed_kmh"] >= DRIVING_KMH]
    hour = driving["t_utc"].dt.tz_convert(LOCAL_TZ).dt.hour
    hours = driving.groupby([driving["vehicle"], hour]).size().unstack(0).reindex(range(24), fill_value=0)
    hours = hours.reindex(columns=list(VEHICLES), fill_value=0).fillna(0) / 3600
    fig, ax = figure("Tempo de condução por hora do dia (hora local)")
    w = 0.4
    for i, v in enumerate(VEHICLES):
        ax.bar(hours.index + (i - 0.5) * w, hours[v], width=w, color=COLORS[v], label=v)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hora local")
    ax.set_ylabel("Horas de condução")
    ax.grid(axis="x", visible=False)
    ax.legend()
    for v in VEHICLES:
        print(f"   {v}: total {hours[v].sum():.2f} h, hora com mais condução {int(hours[v].idxmax())}h "
              f"({hours[v].max():.2f} h)")
    save(fig, out, "conducao_por_hora.png")


def fig_trips(trips, out):
    print("4. Viagens: duração (min) e distância (km)")
    trips = trips.assign(duration_min=trips["duration_s"] / 60)
    fig, (a1, a2) = figure("Duração e distância das viagens (um ponto por viagem)", ncols=2, width=8, height=3)
    rng = np.random.default_rng(0)
    for ax, col, label in ((a1, "duration_min", "Duração (min, escala log.)"),
                           (a2, "distance_km", "Distância (km, escala log.)")):
        for i, v in enumerate(VEHICLES):
            x = trips.loc[trips["vehicle"] == v, col].to_numpy()
            ax.scatter(x, i + rng.uniform(-0.15, 0.15, len(x)), s=18, color=COLORS[v],
                       edgecolors="white", linewidths=0.5)
            ax.plot([np.median(x)] * 2, [i - 0.3, i + 0.3], color=INK, linewidth=1.5)
        ax.set_xscale("log")
        ax.set_xticks([t for t in (0.5, 1, 2, 5, 10, 20, 50, 100) if
                       trips[col].min() / 1.5 <= t <= trips[col].max() * 1.5])
        ax.xaxis.set_major_formatter(DECIMAL_COMMA)
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda val, _: ""))
        ax.set_yticks(range(len(VEHICLES)), VEHICLES)
        ax.set_ylim(-0.6, len(VEHICLES) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(label)
    fig.supxlabel("Traço preto: mediana", fontsize=8, color=MUTED)
    for v in VEHICLES:
        t = trips[trips["vehicle"] == v]
        print(f"   {v}: {len(t)} viagens, duração mediana {t['duration_min'].median():.1f} min "
              f"(máx. {t['duration_min'].max():.1f}), distância mediana {t['distance_km'].median():.1f} km "
              f"(máx. {t['distance_km'].max():.1f}), total {t['distance_km'].sum():.0f} km")
    save(fig, out, "viagens_duracao_distancia.png")


def fig_accelerometer(series, out):
    print("5. Acelerómetro por veículo (mG), mediana [IQR]")
    axes_cols = (("acc_x_mg", "x"), ("acc_y_mg", "y"), ("acc_z_mg", "z"))
    fig, axes = figure("Acelerómetro por veículo: distribuições diferentes em cada eixo", ncols=3, width=8)
    for ax, (col, name) in zip(axes, axes_cols):
        data = [series.loc[series["vehicle"] == v, col].dropna() for v in VEHICLES]
        box = ax.boxplot(data, tick_labels=VEHICLES, showfliers=False, widths=0.5, patch_artist=True,
                         medianprops={"color": INK, "linewidth": 1.5})
        for patch, v in zip(box["boxes"], VEHICLES):
            patch.set_facecolor(COLORS[v])
            patch.set_edgecolor(COLORS[v])
        ax.set_title(f"Eixo {name}")
        ax.grid(axis="x", visible=False)
        print(f"   eixo {name}: " + ", ".join(
            f"{v} {d.median():.0f} [{d.quantile(0.25):.0f}, {d.quantile(0.75):.0f}]" for v, d in zip(VEHICLES, data)))
    axes[0].set_ylabel("Aceleração (mG)")
    fig.supxlabel("Caixas: quartis; bigodes: 1,5 IQR; sem valores extremos", fontsize=8, color=MUTED)
    save(fig, out, "acelerometro_por_veiculo.png")


def fig_observations(series, out):
    print("6. Observações reais vs interpolação")
    fig, (a1, a2) = figure("Observações reais e interpolação na série a 1 Hz", ncols=2, width=8)
    share = series.groupby("vehicle")["obs"].mean().reindex(list(VEHICLES))
    bars = a1.bar(VEHICLES, share * 100, color=[COLORS[v] for v in VEHICLES], width=0.5)
    a1.bar_label(bars, labels=[f"{s:.1%}".replace(".", ",") for s in share], padding=2, color=INK)
    a1.set_ylabel("Linhas com observação real (%)")
    a1.set_ylim(0, 100)
    a1.grid(axis="x", visible=False)
    top = int(series["since_obs_s"].max())
    step_hist(a2, by_vehicle(series, "since_obs_s"), bins=np.arange(-0.5, top + 1.5, 1))
    a2.set_xlabel("Segundos desde a última observação")
    a2.set_xlim(-0.5, min(top, 30) + 0.5)
    print(f"   global: {series['obs'].mean():.1%} das linhas são observações")
    for v in VEHICLES:
        s = series.loc[series["vehicle"] == v, "since_obs_s"]
        print(f"   {v}: {share[v]:.1%} observações, since_obs_s mediana {s.median():.0f}, "
              f"p90 {s.quantile(0.9):.0f}, máx. {s.max()}")
    save(fig, out, "observacoes_vs_interpolacao.png")


def fig_passes(cells, out):
    print("7. Passagens por célula")
    fig, ax = figure("Passagens por célula de 200 m")
    top = int(cells["n_passes"].max())
    ax.hist(cells["n_passes"], bins=np.arange(0.5, top + 1.5, 1), color=NEUTRAL)
    ax.axvline(segments.MIN_PASSES - 0.5, color=INK, linestyle="--", linewidth=1)
    ax.annotate(f"limiar: {segments.MIN_PASSES} passagens", (segments.MIN_PASSES - 0.5, 1),
                xycoords=("data", "axes fraction"), xytext=(4, -12), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Passagens por célula")
    ax.set_ylabel("Número de células")
    ax.grid(axis="x", visible=False)
    rep = cells[cells["reportable"]]
    print(f"   células com passagem {len(cells)}, reportáveis (>= {segments.MIN_PASSES}) {len(rep)}, "
          f"mediana nas reportáveis {rep['n_passes'].median():.0f}, máx. {top}")
    save(fig, out, "passagens_por_celula.png")


def fig_map(series, pass_id, cells, out):
    print("8. Mapa de células reportáveis (PRIVADO)")
    pass_rows = series.loc[pass_id >= 0]
    rep = cells[cells["reportable"]]
    rep = rep.assign(speed=rep["cell_id"].map(pass_rows.groupby("cell_id")["speed_kmh"].mean()))
    vehicles_of = pass_rows.groupby("cell_id")["vehicle"].unique()
    norm = Normalize(rep["speed"].min(), rep["speed"].max())
    # The two vehicles drive in separate areas, so one panel each keeps both legible.
    fig, axes = figure(f"Velocidade média por célula de 200 m (agregado; só células com "
                       f">= {segments.MIN_PASSES} passagens)", ncols=2, width=9, height=5)
    for ax, v in zip(axes, VEHICLES):
        sub = rep[rep["cell_id"].map(lambda c: v in vehicles_of[c])]
        # Local metres from the panel's own corner: equal aspect and no absolute position on the figure.
        x = (sub["lon_c"] - sub["lon_c"].min()) * np.cos(np.radians(preprocess.LAT0)) * 111320
        y = (sub["lat_c"] - sub["lat_c"].min()) * 111320
        half = preprocess.CELL_M / 2
        squares = PatchCollection([Rectangle((xi - half, yi - half), 2 * half, 2 * half) for xi, yi in zip(x, y)],
                                  cmap=SPEED_CMAP, norm=norm, linewidths=0.8, edgecolors="face")
        squares.set_array(sub["speed"].to_numpy())
        ax.add_collection(squares)
        extent = max(x.max(), y.max(), 1000)
        ax.set_xlim(-0.05 * extent, x.max() + 0.05 * extent)
        ax.set_ylim(-0.15 * extent, y.max() + 0.05 * extent)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        bar_km = next(k for k in (20, 10, 5, 2, 1, 0.5) if k * 1000 <= 0.3 * extent)
        y_bar = -0.1 * extent
        ax.plot([0, bar_km * 1000], [y_bar, y_bar], color=INK, linewidth=2)
        ax.text(bar_km * 500, y_bar + 0.02 * extent, f"{bar_km:g} km".replace(".", ","), ha="center", va="bottom", fontsize=8)
        ax.set_title(f"{v}: {len(sub)} células")
    fig.colorbar(squares, ax=axes, shrink=0.7, label="Velocidade média nas passagens (km/h)")
    print(f"   {len(rep)} células, velocidade média por célula: mediana {rep['speed'].median():.1f} km/h, "
          f"p10 {rep['speed'].quantile(0.1):.1f}, p90 {rep['speed'].quantile(0.9):.1f}")
    print("   ATENÇÃO: figura privada. Não publicar até o professor confirmar o que pode ser divulgado.")
    save(fig, out, "mapa_celulas.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", required=True)
    parser.add_argument("--processed", default="data/processed/v1")
    parser.add_argument("--out", default="figuras")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    processed, out = Path(args.processed), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    series = pd.read_parquet(processed / "series.parquet")
    trips = pd.read_parquet(processed / "trips.parquet")
    pass_id = segments.assign_passes(series)
    cells = segments.cell_table(series, pass_id)

    fig_intervals(raw_intervals(args.raw), out)
    fig_speed(series, out)
    fig_hours(series, out)
    fig_trips(trips, out)
    fig_accelerometer(series, out)
    fig_observations(series, out)
    fig_passes(cells, out)
    fig_map(series, pass_id, cells, out)


if __name__ == "__main__":
    main()
