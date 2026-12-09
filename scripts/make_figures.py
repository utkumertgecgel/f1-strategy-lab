"""Render the README figures from real cached OpenF1 data.

Usage:
    python -m scripts.make_figures
    python -m scripts.make_figures --year 2024 --gp Melbourne --driver VER

Writes PNGs into ``assets/``. Kept deliberately separate from the Streamlit app
so the figures in the README can be regenerated and reviewed in a pull request.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CACHE_DIR  # noqa: E402
from src.degradation import (  # noqa: E402
    build_stint_frame,
    compound_deg_summary,
    degradation_curve_frame,
    fit_compound_pace,
    pace_table,
)
from src.openf1 import OpenF1Client  # noqa: E402
from src.race_data import COMPOUND_COLORS, load_race  # noqa: E402
from src.strategy import (  # noqa: E402
    SimConfig,
    actual_strategy,
    candidate_strategies,
    compare_with_actual,
    rank_strategies,
    strategy_box_frame,
)

ASSETS = Path(__file__).resolve().parents[1] / "assets"

PAPER = "#0B0B0E"
PANEL = "#13131A"
TEXT = "#E8E8EA"
SUBTLE = "#9A9AA2"
ACCENT = "#00E5A0"
ACCENT_2 = "#4C6FFF"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PAPER,
            "axes.facecolor": PANEL,
            "axes.edgecolor": "#2A2A32",
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "text.color": TEXT,
            "xtick.color": SUBTLE,
            "ytick.color": SUBTLE,
            "grid.color": "#24242C",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "figure.dpi": 150,
        }
    )


def _resolve(client: OpenF1Client, year: int, place: str) -> dict:
    for session in client.race_sessions(year):
        location = session.get("location") or session.get("circuit_short_name") or ""
        if place.lower() in location.lower():
            return session
    raise SystemExit(f"No race session matched {year} {place!r}")


def figure_degradation(race, driver_number: int) -> Path:
    paces = fit_compound_pace(race, driver_number)
    curves = degradation_curve_frame(paces, max_life=32)
    laps = race.laps[race.laps["driver_number"] == driver_number]

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.15, 1]}
    )

    for compound, group in laps.groupby("compound"):
        ax_left.scatter(
            group["tyre_life"],
            group["lap_time_corr"],
            s=26,
            alpha=0.55,
            color=COMPOUND_COLORS.get(compound, "#888"),
            label=f"{compound} laps",
            edgecolors="none",
        )
    for compound, group in curves.groupby("compound"):
        ax_left.plot(
            group["tyre_life"],
            group["lap_time"],
            color=COMPOUND_COLORS.get(compound, "#888"),
            linewidth=2.4,
            label=f"{compound} fit",
        )
    ax_left.set_xlabel("Tyre age (laps)")
    ax_left.set_ylabel("Fuel-corrected lap time (s)")
    ax_left.set_title("Degradation fits vs. real laps")
    ax_left.grid(alpha=0.35)
    ax_left.legend(frameon=False, fontsize=8, ncol=2)

    table = pace_table(paces)
    ax_right.axis("off")
    textual = ax_right.table(
        cellText=table.astype(str).values,
        colLabels=table.columns,
        loc="center",
        cellLoc="center",
    )
    textual.auto_set_font_size(False)
    textual.set_fontsize(8.5)
    textual.scale(1, 1.7)
    for (row, _col), cell in textual.get_celld().items():
        cell.set_edgecolor("#2A2A32")
        cell.set_facecolor(PANEL if row else "#1D1D26")
        cell.get_text().set_color(TEXT)
    ax_right.set_title("Fitted parameters", pad=18)

    fig.suptitle(
        f"{race.label} — tyre degradation ({laps['name_acronym'].iloc[0] if not laps.empty else ''})",
        color=TEXT,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = ASSETS / "figure_degradation.png"
    fig.savefig(path, facecolor=PAPER)
    plt.close(fig)
    return path


def figure_strategies(race, driver_number: int) -> Path:
    paces = fit_compound_pace(race, driver_number)
    available = [c for c in paces if c in ("SOFT", "MEDIUM", "HARD")]
    config = SimConfig(total_laps=race.n_laps, pit_loss=race.pit_loss, n_sims=1500)
    strategies = candidate_strategies(available, race.n_laps, max_stops=2, step=3)
    table, results = rank_strategies(strategies, paces, config, top_n=8)
    box = strategy_box_frame(results, table["strategy"].tolist()[:6])

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.1, 1]}
    )

    order = table["strategy"].tolist()[:6]
    data = [box.loc[box["strategy"] == name, "total_time"].to_numpy() for name in order]
    positions = np.arange(len(order))[::-1]
    parts = ax_left.boxplot(
        data,
        vert=False,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#FFD400", "linewidth": 2},
    )
    for index, patch in enumerate(parts["boxes"]):
        patch.set_facecolor(ACCENT if index == 0 else ACCENT_2)
        patch.set_alpha(0.85)
        patch.set_edgecolor("none")
    ax_left.set_yticks(positions)
    ax_left.set_yticklabels(order, fontsize=8.5)
    ax_left.set_xlabel("Simulated total race time (s)")
    ax_left.set_title("Finishing-time distribution")
    ax_left.grid(alpha=0.3, axis="x")

    top = table.head(10).iloc[::-1]
    colours = [ACCENT if gap < 0.5 else "#38405E" for gap in top["gap_to_best"]]
    ax_right.barh(np.arange(len(top)), top["gap_to_best"], color=colours, height=0.62)
    ax_right.set_yticks(np.arange(len(top)))
    ax_right.set_yticklabels(top["strategy"], fontsize=8.5)
    ax_right.set_xlabel("Gap to best plan (s)")
    ax_right.set_title("Ranked strategies")
    ax_right.grid(alpha=0.3, axis="x")

    best = table.iloc[0]
    comparison = compare_with_actual(table, paces, config, actual_strategy(race, driver_number))
    subtitle = (
        f"{race.label} · best: {best['strategy']} · win probability {best['win_prob'] * 100:.0f}%"
    )
    if comparison:
        subtitle += f" · {comparison['gain']:.1f}s faster than the actual plan"
    fig.suptitle(subtitle, color=TEXT, fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = ASSETS / "figure_strategies.png"
    fig.savefig(path, facecolor=PAPER)
    plt.close(fig)
    return path


def figure_benchmark(year: int, locations: list[str]) -> Path | None:
    from src.degradation import benchmark_stint_models

    client = OpenF1Client(cache_dir=CACHE_DIR)
    races = []
    for location in locations:
        try:
            session = _resolve(client, year, location)
        except SystemExit:
            continue
        races.append(load_race(client, session))
    if len(races) < 3:
        print("not enough races for the benchmark figure, skipping")
        return None

    frame = build_stint_frame(races)
    summary = benchmark_stint_models(frame)
    compound = compound_deg_summary(frame)

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1, 1]}
    )

    ordered = summary.iloc[::-1]
    colours = [ACCENT_2 if name == "Gradient boosting" else ACCENT for name in ordered["model"]]
    ax_left.barh(ordered["model"], ordered["mae"], color=colours, height=0.6)
    for index, value in enumerate(ordered["mae"]):
        ax_left.text(value, index, f" {value:.4f}", va="center", fontsize=9, color=TEXT)
    ax_left.set_xlabel("MAE of the degradation rate (s/lap)")
    ax_left.set_title("Leave-one-race-out error")
    ax_left.grid(alpha=0.3, axis="x")

    x = np.arange(len(compound))
    ax_right.bar(
        x,
        compound["mean"],
        color=[COMPOUND_COLORS.get(c, "#888") for c in compound["compound"]],
        width=0.6,
    )
    ax_right.errorbar(
        x,
        compound["mean"],
        yerr=[compound["mean"] - compound["p25"], compound["p75"] - compound["mean"]],
        fmt="none",
        ecolor=SUBTLE,
        capsize=5,
    )
    ax_right.set_xticks(x)
    ax_right.set_xticklabels(compound["compound"])
    ax_right.set_ylabel("Degradation rate (s/lap)")
    ax_right.set_title("Measured rate per compound (IQR)")
    ax_right.grid(alpha=0.3, axis="y")

    fig.suptitle(
        f"Degradation benchmark — {len(races)} races, {len(frame)} stints",
        color=TEXT,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = ASSETS / "figure_benchmark.png"
    fig.savefig(path, facecolor=PAPER)
    plt.close(fig)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--gp", default="Melbourne")
    parser.add_argument("--driver", default=None, help="Driver acronym, e.g. VER")
    args = parser.parse_args()

    ASSETS.mkdir(parents=True, exist_ok=True)
    _style()

    client = OpenF1Client(cache_dir=CACHE_DIR)
    session = _resolve(client, args.year, args.gp)
    race = load_race(client, session)

    if args.driver:
        driver_number = race.driver_number_from_label(
            next(option for option in race.driver_options() if option.startswith(args.driver))
        )
    else:
        multi = race.stints.groupby("driver_number")["stint_number"].nunique()
        driver_number = int(multi[multi >= 2].index[0])

    print("·", figure_degradation(race, driver_number))
    print("·", figure_strategies(race, driver_number))
    benchmark = figure_benchmark(
        args.year,
        ["Sakhir", "Melbourne", "Spielberg", "Silverstone", "Monza", "Barcelona"],
    )
    if benchmark:
        print("·", benchmark)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
