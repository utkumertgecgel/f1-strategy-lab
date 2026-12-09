"""Strategy model tests: the physics has to be right before the UI matters."""

from __future__ import annotations

import numpy as np
import pytest

from src.strategy import (
    SimConfig,
    Strategy,
    actual_strategy,
    candidate_strategies,
    fuel_correction,
    rank_strategies,
    simulate,
    strategy_box_frame,
    strategy_lap_trace,
)


class TestStrategyValidation:
    def test_rejects_mismatched_compound_count(self):
        with pytest.raises(ValueError):
            Strategy(compounds=("MEDIUM",), pit_laps=(10, 20))

    def test_stint_lengths_sum_to_race_distance(self):
        strategy = Strategy(compounds=("MEDIUM", "HARD"), pit_laps=(20,))
        assert sum(strategy.stint_lengths(57)) == 57
        assert strategy.stint_lengths(57) == [20, 37]

    def test_two_stop_lengths(self):
        strategy = Strategy(compounds=("SOFT", "MEDIUM", "HARD"), pit_laps=(15, 35))
        assert strategy.stint_lengths(57) == [15, 20, 22]

    def test_stops_property(self):
        assert Strategy(("MEDIUM", "HARD"), (20,)).stops == 1
        assert Strategy(("SOFT", "MEDIUM", "HARD"), (15, 35)).stops == 2

    @pytest.mark.parametrize(
        "pit_laps",
        [(0,), (57,), (58,), (30, 30), (40, 20)],
    )
    def test_invalid_pit_laps_rejected(self, pit_laps):
        compounds = ("MEDIUM", "HARD") if len(pit_laps) == 1 else ("SOFT", "MEDIUM", "HARD")
        strategy = Strategy(compounds, pit_laps)
        assert strategy.is_valid(57, min_stint=5) is False

    def test_valid_strategy_accepted(self):
        assert Strategy(("MEDIUM", "HARD"), (25,)).is_valid(57, min_stint=5)

    def test_min_stint_enforced(self):
        # A 3-lap final stint is below the minimum.
        assert Strategy(("MEDIUM", "HARD"), (54,)).is_valid(57, min_stint=5) is False


class TestSimulation:
    def test_zero_noise_is_deterministic(self, simple_paces):
        config = SimConfig(total_laps=57, n_sims=50, deg_noise=0.0, pit_noise=0.0)
        strategy = Strategy(("MEDIUM", "HARD"), (25,))
        first = simulate(strategy, simple_paces, config)
        second = simulate(strategy, simple_paces, config)
        np.testing.assert_allclose(first.times, second.times)

    def test_extra_stop_costs_time_when_tyres_are_identical(self, simple_paces):
        """With no degradation, a second stop can only lose time."""
        flat = {
            name: type(pace)(
                pace.compound, pace.base_lap, 0.0, 0.0, pace.n_laps, pace.rmse, pace.source
            )
            for name, pace in simple_paces.items()
        }
        config = SimConfig(total_laps=57, n_sims=200, deg_noise=0.0, pit_noise=0.0, pit_loss=21.0)
        one_stop = simulate(Strategy(("HARD", "HARD"), (28,)), flat, config)
        two_stop = simulate(Strategy(("HARD", "HARD", "HARD"), (19, 38)), flat, config)
        assert two_stop.mean > one_stop.mean

    def test_degradation_increases_race_time(self, simple_paces):
        steep = {
            name: type(pace)(pace.compound, pace.base_lap, 0.25, 0.0, pace.n_laps, pace.rmse)
            for name, pace in simple_paces.items()
        }
        config = SimConfig(total_laps=57, n_sims=200, deg_noise=0.0, pit_noise=0.0)
        strategy = Strategy(("MEDIUM", "HARD"), (25,))
        mild = simulate(strategy, simple_paces, config)
        severe = simulate(strategy, steep, config)
        assert severe.mean > mild.mean

    def test_distribution_is_ordered(self, simple_paces):
        result = simulate(
            Strategy(("MEDIUM", "HARD"), (25,)),
            simple_paces,
            SimConfig(total_laps=57, n_sims=500, deg_noise=0.2),
        )
        assert result.p05 <= result.median <= result.p95

    def test_missing_compound_raises(self, simple_paces):
        with pytest.raises(ValueError):
            simulate(
                Strategy(("INTERMEDIATE", "HARD"), (20,)),
                simple_paces,
                SimConfig(total_laps=57, n_sims=10),
            )

    def test_output_shape_matches_sim_count(self, simple_paces):
        config = SimConfig(total_laps=57, n_sims=321)
        result = simulate(Strategy(("MEDIUM", "HARD"), (25,)), simple_paces, config)
        assert result.times.shape == (321,)

    def test_safety_car_increases_mean_time(self, simple_paces):
        strategy = Strategy(("MEDIUM", "HARD"), (25,))
        calm = simulate(
            strategy, simple_paces, SimConfig(total_laps=57, n_sims=400, sc_probability=0.0)
        )
        chaotic = simulate(
            strategy, simple_paces, SimConfig(total_laps=57, n_sims=400, sc_probability=0.05)
        )
        assert chaotic.mean > calm.mean


class TestFuelCorrection:
    def test_fuel_term_decreases_over_the_race(self):
        config = SimConfig(total_laps=50, total_fuel=100.0, fuel_effect=0.03)
        assert fuel_correction(1, config) > fuel_correction(40, config)

    def test_fuel_term_is_never_negative(self):
        config = SimConfig(total_laps=50)
        assert fuel_correction(50, config) >= 0.0
        assert fuel_correction(999, config) >= 0.0


class TestCandidates:
    def test_generates_both_one_and_two_stop_plans(self):
        strategies = candidate_strategies(["SOFT", "MEDIUM", "HARD"], 57, max_stops=2, step=5)
        assert strategies
        assert {s.stops for s in strategies} == {1, 2}

    def test_all_candidates_are_valid(self):
        for strategy in candidate_strategies(["MEDIUM", "HARD"], 57, max_stops=2, step=4):
            assert strategy.is_valid(57)

    def test_no_duplicates(self):
        strategies = candidate_strategies(["MEDIUM", "HARD"], 57, max_stops=2, step=4)
        keys = {(s.compounds, s.pit_laps) for s in strategies}
        assert len(keys) == len(strategies)

    def test_empty_compound_list(self):
        assert candidate_strategies([], 57) == []

    def test_too_short_race(self):
        assert candidate_strategies(["SOFT", "MEDIUM"], 6, min_stint=5) == []


class TestRanking:
    def test_table_is_sorted_by_mean(self, simple_paces):
        config = SimConfig(total_laps=57, n_sims=200, pit_loss=21.0)
        strategies = candidate_strategies(["MEDIUM", "HARD"], 57, max_stops=1, step=6)
        table, results = rank_strategies(strategies, simple_paces, config)
        assert not table.empty
        assert table["mean"].is_monotonic_increasing
        assert (table["gap_to_best"] >= 0).all()
        assert len(results) == len(strategies)

    def test_win_probabilities_are_fractions(self, simple_paces):
        config = SimConfig(total_laps=57, n_sims=300)
        strategies = candidate_strategies(["MEDIUM", "HARD"], 57, max_stops=1, step=8)
        table, _ = rank_strategies(strategies, simple_paces, config)
        assert ((table["win_prob"] >= 0) & (table["win_prob"] <= 1)).all()

    def test_best_strategy_has_the_highest_win_probability(self, simple_paces):
        config = SimConfig(total_laps=57, n_sims=400, deg_noise=0.1)
        strategies = candidate_strategies(["MEDIUM", "HARD"], 57, max_stops=1, step=8)
        table, _ = rank_strategies(strategies, simple_paces, config)
        assert table.iloc[0]["win_prob"] == table["win_prob"].max()


class TestTracing:
    def test_trace_covers_every_lap(self, simple_paces):
        strategy = Strategy(("MEDIUM", "HARD"), (25,))
        trace = strategy_lap_trace(strategy, simple_paces, SimConfig(total_laps=57))
        assert len(trace) == 57
        assert trace["lap"].tolist() == list(range(1, 58))

    def test_trace_marks_pit_lap(self, simple_paces):
        strategy = Strategy(("MEDIUM", "HARD"), (25,))
        trace = strategy_lap_trace(strategy, simple_paces, SimConfig(total_laps=57))
        assert trace.loc[trace["lap"] == 25, "is_pit_lap"].all()

    def test_tyre_life_resets_after_the_stop(self, simple_paces):
        strategy = Strategy(("MEDIUM", "HARD"), (25,))
        trace = strategy_lap_trace(strategy, simple_paces, SimConfig(total_laps=57))
        assert trace.loc[trace["lap"] == 26, "tyre_life"].iloc[0] == 1

    def test_box_frame_respects_sample_size(self, simple_paces):
        config = SimConfig(total_laps=57, n_sims=100)
        strategies = candidate_strategies(["MEDIUM", "HARD"], 57, max_stops=1, step=20)
        table, results = rank_strategies(strategies, simple_paces, config)
        frame = strategy_box_frame(results, table["strategy"].tolist()[:2], n=50)
        assert len(frame) <= 100
        assert set(frame.columns) == {"strategy", "total_time"}


def test_actual_strategy_is_rebuilt_from_stints(synthetic_race):
    strategy = actual_strategy(synthetic_race, 1)
    assert strategy is not None
    assert strategy.compounds == ("MEDIUM", "HARD")
    assert strategy.pit_laps == (30,)


def test_actual_strategy_returns_none_for_unknown_driver(synthetic_race):
    assert actual_strategy(synthetic_race, 99) is None
