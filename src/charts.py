"""Altair chart builders.

All charts are pure functions returning ``alt.Chart`` objects: they take tidy
DataFrames and return something the app can render. Keeping them here means the
app file stays about interaction, not about axis formatting.
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from .race_data import COMPOUND_COLORS

FONT = "Inter, -apple-system, Segoe UI, sans-serif"
GRID = "#2A2A2E"
TEXT = "#E8E8EA"
SUBTLE = "#9A9AA2"
PAPER = "#111114"


def _theme(chart: alt.Chart, height: int = 320) -> alt.Chart:
    """Apply the dark house style to a layered chart."""
    return chart.properties(height=height, background=PAPER).configure_view(strokeWidth=0)


def compound_scale(compounds: list[str]) -> alt.Scale:
    domain = [c for c in COMPOUND_COLORS if c in set(compounds)]
    return alt.Scale(
        domain=domain or list(set(compounds)),
        range=[COMPOUND_COLORS.get(c, "#8C8C8C") for c in (domain or list(set(compounds)))],
    )


def lap_time_scatter(laps: pd.DataFrame, driver_number: int, team_colour: str) -> alt.Chart:
    """Lap time vs lap number, coloured by compound, pit laps highlighted."""
    data = laps[laps["driver_number"] == driver_number].copy()
    if data.empty:
        return alt.Chart(pd.DataFrame({"lap": [], "time": []}))

    data["clean_time"] = data["lap_duration"]
    base = alt.Chart(data).encode(
        x=alt.X("lap_number:Q", title="Lap", axis=alt.Axis(grid=True, gridColor=GRID)),
        y=alt.Y(
            "clean_time:Q",
            title="Lap time (s)",
            scale=alt.Scale(zero=False),
            axis=alt.Axis(grid=True, gridColor=GRID),
        ),
    )
    points = base.mark_circle(size=55, opacity=0.9).encode(
        color=alt.Color(
            "compound:N", scale=compound_scale(data["compound"].tolist()), title="Compound"
        ),
        tooltip=[
            alt.Tooltip("lap_number:Q", title="Lap"),
            alt.Tooltip("clean_time:Q", title="Time", format=".3f"),
            alt.Tooltip("compound:N", title="Tyre"),
            alt.Tooltip("tyre_life:Q", title="Tyre age"),
        ],
    )
    sc = data[data["is_sc_lap"]]
    layers = points
    if not sc.empty:
        layers = layers + alt.Chart(sc).mark_point(
            size=220, shape="cross", color="#FF6B6B", opacity=0.9
        ).encode(x="lap_number:Q", y="clean_time:Q")

    return _theme(layers, 340)


def degradation_curves(curves: pd.DataFrame) -> alt.Chart:
    """Fitted degradation curves, one line per compound."""
    if curves.empty:
        return alt.Chart(pd.DataFrame({"tyre_life": [], "delta": []})).mark_line()
    return _theme(
        alt.Chart(curves)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("tyre_life:Q", title="Tyre age (laps)"),
            y=alt.Y("delta:Q", title="Time lost vs fresh tyre (s)"),
            color=alt.Color(
                "compound:N", scale=compound_scale(curves["compound"].tolist()), title="Compound"
            ),
            tooltip=["compound:N", "tyre_life:Q", alt.Tooltip("delta:Q", format=".3f")],
        ),
        300,
    )


def compound_box(laps: pd.DataFrame, driver_number: int | None = None) -> alt.Chart:
    """Pace distribution per compound (fuel-corrected), as a box plot."""
    data = laps.copy()
    if driver_number:
        data = data[data["driver_number"] == driver_number]
    if data.empty:
        return alt.Chart(pd.DataFrame({"compound": [], "delta": []})).mark_boxplot()
    data["delta"] = data["lap_time_corr"] - data["lap_time_corr"].min()
    return _theme(
        alt.Chart(data)
        .mark_boxplot(extent=1.5, size=28)
        .encode(
            x=alt.X("compound:N", title="Compound", sort=["SOFT", "MEDIUM", "HARD"]),
            y=alt.Y("delta:Q", title="Gap to best lap (s)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "compound:N", scale=compound_scale(data["compound"].tolist()), legend=None
            ),
        ),
        280,
    )


def strategy_distribution(box: pd.DataFrame, best_name: str) -> alt.Chart:
    """Distribution of simulated total race time per strategy."""
    if box.empty:
        return alt.Chart(pd.DataFrame({"strategy": [], "total_time": []})).mark_boxplot()
    order = box.groupby("strategy")["total_time"].median().sort_values().index.tolist()
    return _theme(
        alt.Chart(box)
        .mark_boxplot(extent=1.5, size=22)
        .encode(
            x=alt.X(
                "total_time:Q", title="Simulated total race time (s)", scale=alt.Scale(zero=False)
            ),
            y=alt.Y("strategy:N", title=None, sort=order),
            color=alt.condition(
                alt.datum.strategy == best_name,
                alt.value("#00E5A0"),
                alt.value("#4C6FFF"),
            ),
            tooltip=["strategy:N", alt.Tooltip("total_time:Q", format=".1f")],
        ),
        360,
    )


def strategy_trace(trace: pd.DataFrame, pit_laps: list[int]) -> alt.Chart:
    """Deterministic lap-by-lap trace of one strategy with pit markers."""
    if trace.empty:
        return alt.Chart(pd.DataFrame({"lap": [], "lap_time": []})).mark_line()
    line = (
        alt.Chart(trace)
        .mark_line(strokeWidth=2, color="#4C6FFF")
        .encode(
            x=alt.X("lap:Q", title="Lap"),
            y=alt.Y("lap_time:Q", title="Lap time (s)", scale=alt.Scale(zero=False)),
            tooltip=[
                "lap:Q",
                "compound:N",
                alt.Tooltip("lap_time:Q", format=".3f"),
                "tyre_life:Q",
            ],
        )
    )
    stops = trace[trace["lap"].isin(pit_laps)]
    layers = line
    if not stops.empty:
        layers = layers + alt.Chart(stops).mark_rule(color="#FFD400", strokeDash=[4, 4]).encode(
            x="lap:Q"
        )
    return _theme(layers, 300)


def gap_chart(table: pd.DataFrame) -> alt.Chart:
    """Horizontal bar chart of time lost to the best strategy."""
    if table.empty:
        return alt.Chart(pd.DataFrame({"strategy": [], "gap_to_best": []})).mark_bar()
    data = table.head(10).copy()
    return _theme(
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("strategy:N", sort="x", title=None),
            x=alt.X("gap_to_best:Q", title="Gap to best (s)"),
            color=alt.condition(
                alt.datum.gap_to_best < 0.5, alt.value("#00E5A0"), alt.value("#4C6FFF")
            ),
            tooltip=["strategy:N", alt.Tooltip("gap_to_best:Q", format=".2f")],
        ),
        300,
    )


def benchmark_chart(summary: pd.DataFrame) -> alt.Chart:
    """MAE per estimator, best at the top, gradient boosting highlighted."""
    if summary.empty:
        return alt.Chart(pd.DataFrame({"model": [], "mae": []})).mark_bar()
    data = summary.sort_values("mae", ascending=False)
    return _theme(
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=5, size=34)
        .encode(
            y=alt.Y("model:N", sort=None, title=None),
            x=alt.X("mae:Q", title="Mean absolute error of the degradation rate (s/lap)"),
            color=alt.condition(
                alt.datum.model == "Gradient boosting",
                alt.value("#4C6FFF"),
                alt.value("#00E5A0"),
            ),
            tooltip=[
                "model:N",
                alt.Tooltip("mae:Q", format=".4f"),
                alt.Tooltip("rmse:Q", format=".4f"),
                alt.Tooltip("bias:Q", format="+.4f"),
            ],
        ),
        260,
    )


def fold_mae_chart(fold_errors: pd.DataFrame) -> alt.Chart:
    """Per-fold MAE for every estimator, so unstable folds are visible."""
    if fold_errors.empty:
        return alt.Chart(pd.DataFrame({"fold": [], "mae": []})).mark_line()
    return _theme(
        alt.Chart(fold_errors)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X("fold:O", title="Held-out race (fold)"),
            y=alt.Y("mae:Q", title="MAE (s/lap)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "model:N",
                scale=alt.Scale(
                    domain=[
                        "Global constant",
                        "Race-field mean",
                        "Shrunk race mean",
                        "Gradient boosting",
                    ],
                    range=["#9A9AA2", "#00E5A0", "#FFD400", "#4C6FFF"],
                ),
                title=None,
            ),
            tooltip=["fold:O", "model:N", alt.Tooltip("mae:Q", format=".4f")],
        ),
        300,
    )


def predicted_vs_observed(
    predicted: np.ndarray, observed: np.ndarray, compounds: np.ndarray
) -> alt.Chart:
    """Out-of-fold prediction against the measured stint degradation rate."""
    if len(predicted) == 0:
        return alt.Chart(pd.DataFrame({"predicted": [], "observed": []})).mark_point()
    frame = pd.DataFrame({"predicted": predicted, "observed": observed, "compound": compounds})
    limit = float(max(frame["predicted"].max(), frame["observed"].max()) * 1.05)
    points = (
        alt.Chart(frame)
        .mark_circle(size=48, opacity=0.65)
        .encode(
            x=alt.X(
                "observed:Q", title="Measured rate (s/lap)", scale=alt.Scale(domain=[0, limit])
            ),
            y=alt.Y(
                "predicted:Q", title="Predicted rate (s/lap)", scale=alt.Scale(domain=[0, limit])
            ),
            color=alt.Color(
                "compound:N", scale=compound_scale(frame["compound"].tolist()), title="Compound"
            ),
            tooltip=[
                "compound:N",
                alt.Tooltip("observed:Q", format=".4f"),
                alt.Tooltip("predicted:Q", format=".4f"),
            ],
        )
    )
    identity = (
        alt.Chart(pd.DataFrame({"x": [0, limit], "y": [0, limit]}))
        .mark_line(color="#5A5A66", strokeDash=[5, 5])
        .encode(x="x:Q", y="y:Q")
    )
    return _theme(points + identity, 320)


def stint_timeline(stints: pd.DataFrame, drivers: pd.DataFrame) -> alt.Chart:
    """Gantt-style stint map: every driver's race, coloured by compound."""
    if stints.empty:
        return alt.Chart(pd.DataFrame({"driver": [], "start": []})).mark_bar()
    data = stints.copy()
    if not drivers.empty:
        names = drivers.set_index("driver_number")["name_acronym"].to_dict()
        data["driver"] = data["driver_number"].map(names).fillna(data["driver_number"].astype(str))
    else:
        data["driver"] = data["driver_number"].astype(str)
    data["start"] = data["lap_start"]
    data["end"] = data["lap_end"] + 1
    data["driver_start"] = data["lap_start"]
    order = data.groupby("driver")["driver_start"].min().sort_values(ascending=False).index.tolist()
    chart = (
        alt.Chart(data)
        .mark_bar(size=12)
        .encode(
            y=alt.Y("driver:N", title=None, sort=order),
            x=alt.X("start:Q", title="Lap"),
            x2="end:Q",
            color=alt.Color(
                "compound:N", scale=compound_scale(data["compound"].tolist()), title="Compound"
            ),
            tooltip=[
                "driver:N",
                "compound:N",
                alt.Tooltip("lap_start:Q", title="From"),
                alt.Tooltip("lap_end:Q", title="To"),
                alt.Tooltip("tyre_age_at_start:Q", title="Age at start"),
            ],
        )
    )
    return _theme(chart, 480)
