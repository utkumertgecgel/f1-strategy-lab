"""Smoke-test the pipeline against one real race session."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.degradation import degradation_curve_frame, fit_compound_pace, pace_table  # noqa: E402
from src.openf1 import OpenF1Client  # noqa: E402
from src.race_data import load_race  # noqa: E402
from src.strategy import (  # noqa: E402
    SimConfig,
    actual_strategy,
    candidate_strategies,
    compare_with_actual,
    rank_strategies,
)


def main() -> int:
    client = OpenF1Client(cache_dir="data/raw")
    sessions = client.race_sessions(2024)
    session = next(s for s in sessions if "Melbourne" in (s.get("location") or ""))
    print(f"session: {session['year']} {session['location']} key={session['session_key']}")

    race = load_race(client, session)
    print(
        f"label={race.label} laps_all={len(race.laps_all)} clean={len(race.laps)} n_laps={race.n_laps}"
    )
    print(f"pit_loss={race.pit_loss:.2f}s sc_windows={len(race.sc_windows)}")
    print(f"compounds={sorted(race.laps['compound'].unique())}")
    print(f"drivers={len(race.driver_options())}")

    sample = race.driver_options()[0]
    number = race.driver_number_from_label(sample)
    paces = fit_compound_pace(race, number)
    print(f"\npaces for {sample}:")
    print(pace_table(paces).to_string(index=False))

    config = SimConfig(total_laps=race.n_laps, pit_loss=race.pit_loss, n_sims=500)
    strategies = candidate_strategies(sorted(paces.keys()), race.n_laps, max_stops=2, step=4)
    print(f"\ncandidates: {len(strategies)}")
    table, results = rank_strategies(strategies, paces, config, top_n=8)
    if table.empty:
        print("NO STRATEGIES")
        return 1
    print(table[["strategy", "stops", "mean", "gap_to_best", "win_prob"]].to_string(index=False))

    actual = actual_strategy(race, number)
    print(f"\nactual: {actual.name if actual else None}")
    print("comparison:", compare_with_actual(table, paces, config, actual))

    curves = degradation_curve_frame(paces, max_life=30)
    print(f"curve rows: {len(curves)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
