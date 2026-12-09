"""F1 Strategy Lab - Streamlit application.

Four pages, all driven by the same cleaned race dataset:

1. Race overview   - stint map, lap-time trace, safety-car context
2. Tyre degradation - fitted per-compound curves and the data behind them
3. Strategy simulator - Monte Carlo over the candidate pit plans
4. Model lab       - the global degradation model and its honest CV scores
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import charts  # noqa: E402
from src.config import CACHE_DIR, DEMO_RACES  # noqa: E402
from src.degradation import (  # noqa: E402
    benchmark_stint_models,
    build_stint_frame,
    compound_deg_summary,
    degradation_curve_frame,
    fit_compound_pace,
    pace_table,
)
from src.openf1 import OpenF1Client, OpenF1Error  # noqa: E402
from src.race_data import COMPOUND_COLORS, load_race  # noqa: E402
from src.strategy import (  # noqa: E402
    SimConfig,
    actual_strategy,
    candidate_strategies,
    compare_with_actual,
    rank_strategies,
    strategy_box_frame,
    strategy_lap_trace,
)

st.set_page_config(
    page_title="F1 Strategy Lab",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp { background: #0B0B0E; }
    h1, h2, h3, h4 { letter-spacing: -0.02em; }
    .hero {
        background: linear-gradient(120deg, #14141A 0%, #1B1B24 60%, #2A1030 100%);
        border: 1px solid #2A2A32; border-radius: 18px;
        padding: 26px 30px; margin-bottom: 18px;
    }
    .hero h1 { margin: 0; font-size: 2.1rem; }
    .hero p { margin: 8px 0 0; color: #A0A0AC; font-size: 0.98rem; }
    .pill {
        display: inline-block; padding: 3px 11px; border-radius: 999px;
        background: #1F1F28; border: 1px solid #33333D;
        font-size: 0.75rem; color: #C8C8D2; margin-right: 6px;
    }
    div[data-testid="stMetricValue"] { font-size: 1.5rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        background: #15151C; border: 1px solid #262630;
        border-radius: 10px 10px 0 0; padding: 8px 16px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------- caching
@st.cache_resource
def get_client() -> OpenF1Client:
    return OpenF1Client(cache_dir=CACHE_DIR)


@st.cache_data(show_spinner=False)
def get_sessions(year: int) -> list[dict]:
    return get_client().race_sessions(year)


@st.cache_data(show_spinner="Fetching race data from OpenF1...")
def get_race(session: dict) -> object:
    return load_race(get_client(), session)


@st.cache_data(show_spinner=False)
def get_ranked(session: dict, driver_number: int, config: dict, step: int) -> tuple:
    race = get_race(session)
    paces = fit_compound_pace(race, driver_number)
    available = [c for c in paces if c in ("SOFT", "MEDIUM", "HARD")]
    strategies = candidate_strategies(available, race.n_laps, max_stops=2, step=step)
    sim_config = SimConfig(**config)
    table, results = rank_strategies(strategies, paces, sim_config, top_n=10)
    return table, results


@st.cache_data(show_spinner="Loading races and fitting stint degradation rates...")
def get_stint_frame(year: int, locations: tuple[str, ...]) -> tuple:
    """Stint-level degradation table for the benchmark page."""
    races = []
    resolved = []
    for session in get_sessions(year):
        place = session.get("location") or ""
        if place in locations:
            races.append(load_race(get_client(), session))
            resolved.append(place)
    frame = build_stint_frame(races)
    return frame, tuple(resolved)


@st.cache_data(show_spinner="Running leave-one-race-out benchmark...")
def get_benchmark(year: int, locations: tuple[str, ...]) -> tuple:
    frame, resolved = get_stint_frame(year, locations)
    summary = benchmark_stint_models(frame)
    return summary, frame, resolved


# ----------------------------------------------------------------------- sidebar
def sidebar() -> tuple[int, int, dict, int]:
    st.sidebar.markdown("## 🏎️ F1 Strategy Lab")
    st.sidebar.caption("Tyre degradation & pit strategy, from real race data.")

    years = sorted({y for y, _ in DEMO_RACES}, reverse=True)
    year = st.sidebar.selectbox("Season", years, index=0)
    st.session_state["_year"] = year

    try:
        sessions = get_sessions(year)
    except OpenF1Error as exc:
        st.sidebar.error(f"OpenF1 unreachable: {exc}")
        st.stop()

    if not sessions:
        st.sidebar.error("No race sessions found for that season.")
        st.stop()

    labels = [f"{s.get('location') or s.get('circuit_short_name')}" for s in sessions]
    default_index = 0
    for i, s in enumerate(sessions):
        if any(s.get("location") == loc and year == y for y, loc in DEMO_RACES):
            default_index = i
            break
    chosen = st.sidebar.selectbox("Grand Prix", labels, index=default_index)
    session = sessions[labels.index(chosen)]
    st.session_state["_session"] = session

    race = get_race(session)
    options = race.driver_options()
    if not options:
        st.sidebar.error("No drivers available for this session.")
        st.stop()

    # Prefer a driver with at least two stints, so the simulator has something to model.
    stints = race.stints
    multi = set()
    if not stints.empty:
        counts = stints.groupby("driver_number")["stint_number"].nunique()
        multi = set(counts[counts >= 2].index)
    default_driver = 0
    for i, label in enumerate(options):
        if int(race.driver_number_from_label(label)) in multi:
            default_driver = i
            break

    driver_label = st.sidebar.selectbox("Driver", options, index=default_driver)
    driver_number = race.driver_number_from_label(driver_label)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Simulation settings")
    n_sims = st.sidebar.slider("Monte Carlo runs", 500, 5000, 1500, step=500)
    pit_loss = st.sidebar.slider(
        "Pit loss (s)", 12.0, 35.0, float(round(race.pit_loss, 1)), step=0.5
    )
    deg_noise = st.sidebar.slider("Degradation uncertainty", 0.0, 0.5, 0.18, step=0.02)
    sc_prob = st.sidebar.slider("Safety car probability per lap", 0.0, 0.10, 0.02, step=0.005)
    step = st.sidebar.select_slider("Pit-lap search resolution", [1, 2, 3, 4], value=3)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Data: [OpenF1](https://openf1.org). Unofficial project, not affiliated with Formula 1."
    )

    config = {
        "total_laps": int(race.n_laps),
        "pit_loss": float(pit_loss),
        "n_sims": int(n_sims),
        "deg_noise": float(deg_noise),
        "sc_probability": float(sc_prob),
        "seed": 42,
    }
    return int(session["session_key"]), driver_number, config, step


# -------------------------------------------------------------------------- pages
def page_overview(race, driver_number: int) -> None:
    st.markdown("### Race overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Laps", race.n_laps)
    col2.metric("Clean laps modelled", len(race.laps))
    col3.metric("Estimated pit loss", f"{race.pit_loss:.1f}s")
    col4.metric("Safety cars", len(race.sc_windows))

    driver = race.drivers[race.drivers["driver_number"] == driver_number]
    if not driver.empty:
        row = driver.iloc[0]
        st.markdown(
            f"**{row['full_name']}** &nbsp;·&nbsp; {row['team_name']} "
            f"&nbsp;·&nbsp; #{int(row['driver_number'])}"
        )

    if not race.laps_all.empty:
        st.altair_chart(
            charts.lap_time_scatter(race.laps_all, driver_number, "#4C6FFF"),
            width="stretch",
        )
        st.caption(
            "Crosses are laps run under a safety car or red flag. Pit-out laps and "
            "outliers are removed from every model downstream."
        )

    st.markdown("#### Stint map - the whole field")
    if race.stints.empty:
        st.info("No stint data for this session.")
    else:
        st.altair_chart(charts.stint_timeline(race.stints, race.drivers), width="stretch")

    with st.expander("What got cleaned out?"):
        total = len(race.laps_all)
        kept = len(race.laps)
        st.write(
            f"{total} laps fetched → **{kept} kept** for modelling "
            f"({total - kept} removed: pit in/out, safety-car laps, first lap, outliers)."
        )
        dropped = race.laps_all[~race.laps_all.index.isin(race.laps.index)]
        if not dropped.empty:
            summary = pd.DataFrame(
                {
                    "reason": ["pit out", "safety car", "first lap"],
                    "laps": [
                        int(dropped["is_pit_out"].sum()),
                        int(dropped["is_sc_lap"].sum()),
                        int((dropped["lap_number"] == 1).sum()),
                    ],
                }
            )
            st.dataframe(summary, hide_index=True, width="stretch")


def page_degradation(race, driver_number: int) -> None:
    st.markdown("### Tyre degradation")
    st.caption(
        "Lap times are fuel-corrected before fitting, so the curves isolate tyre wear "
        "from the ~110 kg of fuel burned over a race."
    )

    paces = fit_compound_pace(race, driver_number)
    if not paces:
        st.warning("Not enough clean laps on this race to fit degradation curves.")
        return

    table = pace_table(paces)
    curves = degradation_curve_frame(paces, max_life=35)

    left, right = st.columns([1.2, 1])
    with left:
        st.altair_chart(charts.degradation_curves(curves), width="stretch")
    with right:
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "Deg (s/lap)": st.column_config.NumberColumn(format="%.4f"),
                "Curvature": st.column_config.NumberColumn(format="%.5f"),
                "RMSE (s)": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        st.caption(
            "`Source = driver` means the fit used this driver's own laps; `field` is the "
            "fallback when the driver had too few laps on that compound."
        )

    st.markdown("#### Pace distribution per compound")
    st.altair_chart(charts.compound_box(race.laps, driver_number), width="stretch")

    st.markdown("#### Tyre life vs. lap time")
    laps = race.laps[race.laps["driver_number"] == driver_number].copy()
    if laps.empty:
        st.info("No clean laps for this driver.")
        return
    scatter = (
        alt.Chart(laps)
        .mark_circle(size=70, opacity=0.85)
        .encode(
            x=alt.X("tyre_life:Q", title="Tyre age (laps)"),
            y=alt.Y(
                "lap_time_corr:Q", title="Fuel-corrected lap time (s)", scale=alt.Scale(zero=False)
            ),
            color=alt.Color(
                "compound:N",
                scale=alt.Scale(
                    domain=list(COMPOUND_COLORS),
                    range=list(COMPOUND_COLORS.values()),
                ),
                title="Compound",
            ),
            tooltip=[
                "lap_number:Q",
                "compound:N",
                "tyre_life:Q",
                alt.Tooltip("lap_time_corr:Q", format=".3f"),
            ],
        )
        .properties(height=300)
    )
    st.altair_chart(scatter, width="stretch")


def page_simulator(race, session: dict, driver_number: int, config: dict, step: int) -> None:
    st.markdown("### Pit strategy simulator")
    st.caption(
        "Every plausible one- and two-stop plan is simulated thousands of times with "
        "random degradation, random pit-stop execution and a random safety car."
    )

    table, results = get_ranked(session, driver_number, config, step)
    if table.empty:
        st.warning("No feasible strategy found with those compounds. Try a different race.")
        return

    sim_config = SimConfig(**config)
    paces = fit_compound_pace(race, driver_number)
    best = table.iloc[0]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best plan", best["strategy"])
    col2.metric("Expected race time", f"{best['mean']:.1f}s")
    col3.metric("Win probability", f"{best['win_prob'] * 100:.0f}%")
    col4.metric("Strategies evaluated", len(results))

    comparison = compare_with_actual(table, paces, sim_config, actual_strategy(race, driver_number))
    if comparison:
        st.info(
            f"The driver's actual plan was **{comparison['actual_name']}** "
            f"({comparison['actual_mean']:.1f}s modelled). The best plan is "
            f"**{comparison['gain']:.1f}s faster** in expectation."
        )

    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("#### Finishing-time distribution")
        box = strategy_box_frame(results, table["strategy"].tolist()[:8])
        st.altair_chart(charts.strategy_distribution(box, best["strategy"]), width="stretch")
        st.caption(
            "Narrow boxes mean the plan is robust to noise; a short left tail means it "
            "also wins when everything goes right."
        )
    with right:
        st.markdown("#### Gap to the best plan")
        st.altair_chart(charts.gap_chart(table), width="stretch")

    st.markdown("#### Ranked plans")
    display = table[
        [
            "strategy",
            "stops",
            "compounds",
            "pit_laps",
            "mean",
            "gap_to_best",
            "p05",
            "p95",
            "win_prob",
        ]
    ].copy()
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "strategy": "Plan",
            "stops": "Stops",
            "compounds": "Compounds",
            "pit_laps": "Pit laps",
            "mean": st.column_config.NumberColumn("Mean (s)", format="%.1f"),
            "gap_to_best": st.column_config.NumberColumn("Gap (s)", format="%.2f"),
            "p05": st.column_config.NumberColumn("P5 (s)", format="%.1f"),
            "p95": st.column_config.NumberColumn("P95 (s)", format="%.1f"),
            "win_prob": st.column_config.ProgressColumn(
                "Win prob.", format="%.0f%%", min_value=0.0, max_value=1.0
            ),
        },
    )

    st.markdown("#### Inspect one plan")
    chosen = st.selectbox("Plan", table["strategy"].tolist())
    strategy = results[chosen].strategy
    trace = strategy_lap_trace(strategy, paces, sim_config)
    st.altair_chart(charts.strategy_trace(trace, list(strategy.pit_laps)), width="stretch")
    st.caption(
        f"Deterministic trace: {strategy.stops} stop(s), stints "
        + ", ".join(str(length) for length in strategy.stint_lengths(race.n_laps))
        + " laps."
    )


def page_model_lab() -> None:
    st.markdown("### Model lab - can degradation be predicted for an unseen race?")
    st.caption(
        "The target is the **degradation rate of a stint** (seconds lost per lap), fitted "
        "from its own laps first. Four estimators are compared with "
        "**leave-one-race-out** validation: every fold is a race the estimator never saw."
    )

    # Keep the benchmark inside one season: a 2023 Sakhir GP and a 2024 Sakhir GP
    # are different circuits from a set-up point of view, and mixing seasons in a
    # leave-one-race-out split would conflate regulation changes with error.
    season = int(st.session_state.get("_year", DEMO_RACES[0][0]))
    season_races = [loc for year, loc in DEMO_RACES if year == season]
    if len(season_races) < 2:
        season = max(
            {year for year, _ in DEMO_RACES},
            key=lambda y: sum(1 for yy, _ in DEMO_RACES if yy == y),
        )
        season_races = [loc for year, loc in DEMO_RACES if year == season]

    chosen = st.multiselect(
        f"Races to evaluate in {season} (5+ recommended)",
        season_races,
        default=season_races[:6],
        key="model_races",
    )
    if len(chosen) < 2:
        st.warning("Pick at least two races so races can be held out.")
        return

    year = season
    locations = tuple(sorted(chosen))

    with st.spinner("Fitting stint degradation rates and benchmarking..."):
        try:
            summary, frame, resolved = get_benchmark(year, locations)
        except Exception as exc:  # noqa: BLE001 - the user needs the real message
            st.error(f"Benchmark failed: {exc}")
            return

    if frame.empty:
        st.warning("Not enough stint data for those races.")
        return

    best = summary.iloc[0]
    gb = summary[summary["model"] == "Gradient boosting"].iloc[0]
    global_row = summary[summary["model"] == "Global constant"].iloc[0]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best estimator", best["model"])
    col2.metric("Best MAE", f"{best['mae']:.4f} s/lap")
    col3.metric(
        "Gradient boosting", f"{gb['mae']:.4f} s/lap", delta=f"{gb['mae'] - best['mae']:+.4f}"
    )
    col4.metric("Stints / races", f"{int(best['n_stints'])} / {int(best['n_races'])}")

    st.info(
        f"**Finding:** the best predictor is *{best['model']}* at "
        f"{best['mae']:.4f} s/lap. Gradient boosting lands at {gb['mae']:.4f} s/lap, "
        f"{(gb['mae'] / best['mae'] - 1) * 100:.0f}% worse than the best simple estimator, "
        f"and {abs(gb['mae'] - global_row['mae']) / global_row['mae'] * 100:.0f}% "
        f"{'better' if gb['mae'] < global_row['mae'] else 'worse'} than a per-compound constant. "
        "Degradation is dominated by the circuit and the weekend, so the race's own field "
        "average carries more signal than any feature set at this sample size. The app's "
        "simulator therefore fits degradation per race and uses the global prior only as a "
        "floor - which is exactly what the benchmark recommends."
    )

    left, right = st.columns([1, 1.15])
    with left:
        st.markdown("#### Error by estimator")
        st.altair_chart(charts.benchmark_chart(summary), width="stretch")
    with right:
        st.markdown("#### Stability across held-out races")
        st.altair_chart(charts.fold_mae_chart(summary.attrs["fold_errors"]), width="stretch")

    st.markdown("#### Out-of-fold prediction quality")
    predictions = summary.attrs["predictions"][best["model"]]
    st.altair_chart(
        charts.predicted_vs_observed(
            predictions, summary.attrs["observed"], summary.attrs["compound"]
        ),
        width="stretch",
    )

    st.markdown("#### Measured degradation by compound")
    st.dataframe(
        compound_deg_summary(frame),
        hide_index=True,
        width="stretch",
        column_config={
            "mean": st.column_config.NumberColumn("Mean (s/lap)", format="%.4f"),
            "p25": st.column_config.NumberColumn("P25 (s/lap)", format="%.4f"),
            "p75": st.column_config.NumberColumn("P75 (s/lap)", format="%.4f"),
        },
    )

    with st.expander("Full benchmark table"):
        st.dataframe(summary, hide_index=True, width="stretch")
    with st.expander("Method notes"):
        st.markdown(
            """
**Why stint level?** At lap level the target is dominated by traffic, mistakes and
track evolution; a per-compound linear fit was already unbeatable there. Fitting each
stint's own slope first removes that noise and makes the prediction task honest.

**Why leave-one-race-out?** Random splits leak: laps from the same race are highly
correlated, so the model would be scored on information it has already seen. Each fold
here holds out an entire race.

**The four estimators**

| Estimator | What it uses |
|---|---|
| Global constant | One number per compound across all training races |
| Race-field mean | That race's own mean for the compound (needs 3+ stints) |
| Shrunk race mean | Race mean pulled to the global prior by stint length |
| Gradient boosting | Compound, stint length, track temperature, race position, starting tyre age |

**Reported metrics:** MAE and RMSE in seconds per lap, plus bias, so a
systematically optimistic estimator cannot hide behind a good average.
"""
        )
    st.caption(
        "Races resolved: " + ", ".join(resolved) + ". Results are cached; switch the "
        "selection to re-run."
    )


# ---------------------------------------------------------------------------- main
def main() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>🏎️ F1 Strategy Lab</h1>
            <p>Tyre degradation modelling and Monte Carlo pit-strategy simulation on real OpenF1 race data.</p>
            <p style="margin-top:12px">
                <span class="pill">OpenF1 API</span>
                <span class="pill">scikit-learn</span>
                <span class="pill">Monte Carlo</span>
                <span class="pill">Streamlit + Altair</span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    session_key, driver_number, config, step = sidebar()
    session = st.session_state["_session"]
    race = get_race(session)

    tabs = st.tabs(["Race overview", "Tyre degradation", "Strategy simulator", "Model lab"])
    with tabs[0]:
        page_overview(race, driver_number)
    with tabs[1]:
        page_degradation(race, driver_number)
    with tabs[2]:
        page_simulator(race, session, driver_number, config, step)
    with tabs[3]:
        page_model_lab()


if __name__ == "__main__":
    main()
