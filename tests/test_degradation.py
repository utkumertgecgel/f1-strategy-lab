"""Degradation model tests, including the guarantees the README promises."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.degradation import (
    COMPOUND_DEG_FLOOR,
    MIN_LAPS_FOR_FIT,
    CompoundPace,
    benchmark_stint_models,
    build_stint_frame,
    compound_deg_summary,
    degradation_curve_frame,
    fit_compound_pace,
    pace_table,
)


def _race_with_compound(compound: str, n_laps: int, deg: float, base: float = 90.0):
    """Minimal RaceData-like object carrying only what the fitter reads."""
    from src.race_data import RaceData

    laps = pd.DataFrame(
        {
            "driver_number": 1,
            "lap_number": np.arange(1, n_laps + 1),
            "compound": compound,
            "tyre_life": np.arange(1, n_laps + 1, dtype=float),
            "lap_time_corr": base + deg * np.arange(1, n_laps + 1),
            "team_name": "Team A",
            "lap_fraction": np.linspace(0.1, 0.9, n_laps),
            "track_temperature": 30.0,
        }
    )
    return RaceData(
        session={"session_key": 1, "year": 2024, "location": "Test"},
        drivers=pd.DataFrame(
            [
                {
                    "driver_number": 1,
                    "name_acronym": "AAA",
                    "full_name": "A",
                    "team_name": "Team A",
                    "team_colour": "FF0000",
                }
            ]
        ),
        laps=laps,
        laps_all=laps,
        stints=pd.DataFrame(),
        sc_windows=pd.DataFrame(),
        pit_loss=21.0,
        n_laps=n_laps,
    )


class TestCompoundPace:
    def test_lap_time_grows_with_tyre_life(self):
        pace = CompoundPace("MEDIUM", 90.0, 0.08, 0.001, 50, 0.1)
        assert pace.lap_time(20) > pace.lap_time(5)

    def test_loss_at_zero_is_zero(self):
        pace = CompoundPace("SOFT", 90.0, 0.1, 0.001, 50, 0.1)
        assert pace.loss_at(0) == pytest.approx(0.0)

    def test_negative_tyre_life_is_clamped(self):
        pace = CompoundPace("SOFT", 90.0, 0.1, 0.001, 50, 0.1)
        assert pace.loss_at(-5) == pytest.approx(0.0)


class TestFitCompoundPace:
    def test_recovers_a_known_linear_rate(self):
        race = _race_with_compound("MEDIUM", 40, deg=0.07)
        paces = fit_compound_pace(race, driver_number=1)
        assert "MEDIUM" in paces
        assert paces["MEDIUM"].loss_at(10) / 10 == pytest.approx(0.07, abs=0.02)

    def test_short_stint_falls_back_to_prior(self):
        race = _race_with_compound("SOFT", MIN_LAPS_FOR_FIT - 5, deg=0.0)
        paces = fit_compound_pace(race, driver_number=1)
        assert "prior" in paces["SOFT"].source
        assert paces["SOFT"].loss_at(10) / 10 == pytest.approx(COMPOUND_DEG_FLOOR["SOFT"], abs=1e-6)

    def test_never_produces_negative_degradation(self):
        """Tyres do not get faster with age, whatever the data says."""
        race = _race_with_compound("HARD", 40, deg=-0.05)
        paces = fit_compound_pace(race, driver_number=1)
        assert paces["HARD"].deg_linear >= 0.0
        assert paces["HARD"].deg_quad >= 0.0

    def test_deg_floor_respected_for_every_compound(self):
        for compound, floor in COMPOUND_DEG_FLOOR.items():
            race = _race_with_compound(compound, 40, deg=0.0)
            paces = fit_compound_pace(race, driver_number=1)
            if compound not in paces:
                continue
            effective = paces[compound].loss_at(10) / 10
            assert effective >= 0.6 * floor - 1e-9

    def test_falls_back_to_the_field_when_driver_has_too_few_laps(self):
        race = _race_with_compound("MEDIUM", 40, deg=0.06)
        paces = fit_compound_pace(race, driver_number=999)
        assert paces["MEDIUM"].source == "field"

    def test_empty_laps_returns_empty(self):
        race = _race_with_compound("MEDIUM", 40, deg=0.06)
        race.laps = race.laps.iloc[0:0]
        assert fit_compound_pace(race, 1) == {}

    def test_absurd_quadratic_is_rejected(self):
        race = _race_with_compound("MEDIUM", 40, deg=0.07)
        paces = fit_compound_pace(race, driver_number=1)
        assert paces["MEDIUM"].deg_quad <= 0.02


class TestTables:
    def test_pace_table_has_expected_columns(self):
        paces = {"MEDIUM": CompoundPace("MEDIUM", 90.0, 0.06, 0.0, 40, 0.2)}
        table = pace_table(paces)
        assert "Compound" in table.columns
        assert "Deg @10 (s/lap)" in table.columns
        assert len(table) == 1

    def test_empty_pace_table_keeps_columns(self):
        assert list(pace_table({}).columns)

    def test_curve_frame_covers_every_life(self):
        paces = {"MEDIUM": CompoundPace("MEDIUM", 90.0, 0.06, 0.0, 40, 0.2)}
        frame = degradation_curve_frame(paces, max_life=10)
        assert len(frame) == 11
        assert frame["delta"].iloc[0] == pytest.approx(0.0)


class TestStintFrame:
    def test_builds_one_row_per_stint(self, synthetic_race):
        frame = build_stint_frame([synthetic_race])
        # 4 drivers x 2 stints
        assert len(frame) == 8
        assert {"deg_rate", "compound", "n_laps", "event"} <= set(frame.columns)

    def test_recovers_the_synthetic_rate(self, synthetic_race):
        frame = build_stint_frame([synthetic_race])
        medium = frame[frame["compound"] == "MEDIUM"]
        assert medium["deg_rate"].mean() == pytest.approx(0.06, abs=0.02)

    def test_short_stints_are_dropped(self):
        race = _race_with_compound("MEDIUM", 4, deg=0.06)
        race.laps["stint_number"] = 1
        assert build_stint_frame([race], min_laps=6).empty

    def test_empty_input(self):
        assert build_stint_frame([]).empty


class TestBenchmark:
    def _frame(self, n_races: int = 5) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        rows = []
        for race in range(n_races):
            for stint in range(12):
                compound = ["SOFT", "MEDIUM", "HARD"][stint % 3]
                rows.append(
                    {
                        "event": f"2024 Race {race} GP",
                        "driver_number": stint,
                        "stint_number": 1,
                        "team_name": "Team",
                        "compound": compound,
                        "n_laps": int(rng.integers(8, 30)),
                        "tyre_age_start": 0.0,
                        "lap_fraction": float(rng.uniform(0.1, 0.9)),
                        "track_temperature": float(rng.uniform(20, 45)),
                        "deg_rate": 0.03 + 0.05 * (compound == "SOFT") + rng.normal(0, 0.01),
                    }
                )
        return pd.DataFrame(rows)

    def test_returns_every_estimator(self):
        summary = benchmark_stint_models(self._frame())
        assert set(summary["model"]) == {
            "Global constant",
            "Race-field mean",
            "Shrunk race mean",
            "Gradient boosting",
        }

    def test_sorted_by_mae(self):
        summary = benchmark_stint_models(self._frame())
        assert summary["mae"].is_monotonic_increasing

    def test_metrics_are_finite(self):
        summary = benchmark_stint_models(self._frame())
        for column in ("mae", "rmse", "bias"):
            assert np.isfinite(summary[column]).all()

    def test_attrs_carry_predictions_and_folds(self):
        summary = benchmark_stint_models(self._frame())
        assert "predictions" in summary.attrs
        assert set(summary.attrs["predictions"]) == set(summary["model"])
        assert not summary.attrs["fold_errors"].empty

    def test_needs_at_least_two_races(self):
        frame = self._frame(n_races=1)
        with pytest.raises(ValueError):
            benchmark_stint_models(frame)

    def test_compound_summary_shape(self):
        frame = self._frame()
        summary = compound_deg_summary(frame)
        assert set(summary.columns) == {"compound", "stints", "mean", "p25", "p75"}
        assert summary["stints"].sum() == len(frame)
