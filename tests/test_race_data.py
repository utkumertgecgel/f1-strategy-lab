"""Race data pipeline tests: cleaning rules are where silent bugs hide."""

from __future__ import annotations

import pandas as pd
import pytest

from src.race_data import (
    _mad_outliers,
    attach_stints,
    estimate_pit_loss,
    merge_driver_info,
    sc_windows,
)


def _laps(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


class TestScWindows:
    def test_detects_a_safety_car_period(self):
        control = pd.DataFrame(
            [
                {"date": "2024-03-02T15:10:00+00:00", "message": "SAFETY CAR DEPLOYED"},
                {"date": "2024-03-02T15:14:00+00:00", "message": "TRACK CLEAR"},
            ]
        )
        windows = sc_windows(control)
        assert len(windows) == 1
        assert windows.iloc[0]["kind"] == "SC"

    def test_empty_input(self):
        assert sc_windows(pd.DataFrame()).empty

    def test_red_flag_is_labelled(self):
        control = pd.DataFrame(
            [
                {"date": "2024-03-02T15:10:00+00:00", "message": "RED FLAG"},
                {"date": "2024-03-02T15:30:00+00:00", "message": "RACE WILL RESUME"},
            ]
        )
        windows = sc_windows(control)
        assert windows.iloc[0]["kind"] == "RED"

    def test_unterminated_window_is_closed(self):
        control = pd.DataFrame(
            [{"date": "2024-03-02T15:10:00+00:00", "message": "VIRTUAL SAFETY CAR DEPLOYED"}]
        )
        windows = sc_windows(control)
        assert len(windows) == 1
        assert windows.iloc[0]["end"] > windows.iloc[0]["start"]


class TestStintAttachment:
    def test_tyre_life_and_compound_assigned(self):
        laps = _laps(
            [{"driver_number": 1, "lap_number": lap, "lap_duration": 90.0} for lap in range(1, 11)]
        )
        stints = pd.DataFrame(
            [
                {
                    "driver_number": 1,
                    "stint_number": 1,
                    "lap_start": 1,
                    "lap_end": 5,
                    "compound": "soft",
                    "tyre_age_at_start": 0,
                },
                {
                    "driver_number": 1,
                    "stint_number": 2,
                    "lap_start": 6,
                    "lap_end": 10,
                    "compound": "hard",
                    "tyre_age_at_start": 0,
                },
            ]
        )
        result = attach_stints(laps, stints)
        assert result.loc[result["lap_number"] == 1, "compound"].iloc[0] == "SOFT"
        assert result.loc[result["lap_number"] == 1, "tyre_life"].iloc[0] == 1
        assert result.loc[result["lap_number"] == 6, "tyre_life"].iloc[0] == 1
        assert result.loc[result["lap_number"] == 10, "tyre_life"].iloc[0] == 5

    def test_pit_in_lap_is_the_stint_end(self):
        laps = _laps(
            [{"driver_number": 1, "lap_number": lap, "lap_duration": 90.0} for lap in range(1, 9)]
        )
        stints = pd.DataFrame(
            [
                {
                    "driver_number": 1,
                    "stint_number": 1,
                    "lap_start": 1,
                    "lap_end": 4,
                    "compound": "MEDIUM",
                    "tyre_age_at_start": 0,
                },
                {
                    "driver_number": 1,
                    "stint_number": 2,
                    "lap_start": 5,
                    "lap_end": 8,
                    "compound": "HARD",
                    "tyre_age_at_start": 0,
                },
            ]
        )
        result = attach_stints(laps, stints)
        assert result.loc[result["lap_number"] == 4, "is_pit_in"].iloc[0]
        assert result.loc[result["lap_number"] == 5, "is_pit_out"].iloc[0]
        assert not result.loc[result["lap_number"] == 3, "is_pit_in"].iloc[0]

    def test_tyre_age_at_start_is_respected(self):
        laps = _laps(
            [{"driver_number": 1, "lap_number": lap, "lap_duration": 90.0} for lap in range(1, 6)]
        )
        stints = pd.DataFrame(
            [
                {
                    "driver_number": 1,
                    "stint_number": 1,
                    "lap_start": 1,
                    "lap_end": 5,
                    "compound": "SOFT",
                    "tyre_age_at_start": 3,
                }
            ]
        )
        result = attach_stints(laps, stints)
        assert result.loc[result["lap_number"] == 1, "tyre_life"].iloc[0] == 4

    def test_empty_stints_gives_fallbacks(self):
        laps = _laps([{"driver_number": 1, "lap_number": 1, "lap_duration": 90.0}])
        result = attach_stints(laps, pd.DataFrame())
        assert result["compound"].iloc[0] == "UNKNOWN"
        assert result["stint_number"].iloc[0] == 1

    def test_does_not_duplicate_rows(self):
        laps = _laps(
            [{"driver_number": 1, "lap_number": lap, "lap_duration": 90.0} for lap in range(1, 6)]
        )
        stints = pd.DataFrame(
            [
                {
                    "driver_number": 1,
                    "stint_number": 1,
                    "lap_start": 1,
                    "lap_end": 5,
                    "compound": "SOFT",
                    "tyre_age_at_start": 0,
                }
            ]
        )
        result = attach_stints(laps, stints)
        assert len(result) == 5


class TestPitLoss:
    def test_uses_pit_lane_duration_when_available(self):
        pits = pd.DataFrame({"lane_duration": [17.5, 18.0, 17.8]})
        laps = pd.DataFrame()
        value = estimate_pit_loss(laps, pits)
        assert 18.0 < value < 25.0

    def test_clipped_to_plausible_range(self):
        pits = pd.DataFrame({"lane_duration": [80.0, 90.0, 85.0]})
        assert estimate_pit_loss(pd.DataFrame(), pits) <= 40.0

    def test_falls_back_to_default_without_data(self):
        assert estimate_pit_loss(pd.DataFrame()) == pytest.approx(21.0)


class TestOutliers:
    def test_flags_a_single_extreme_value(self):
        values = pd.Series([90.0, 90.1, 90.2, 90.0, 89.9, 140.0])
        flags = _mad_outliers(values)
        assert flags.iloc[-1]
        assert not flags.iloc[:-1].any()

    def test_constant_series_has_no_outliers(self):
        flags = _mad_outliers(pd.Series([90.0] * 10))
        assert not flags.any()


class TestDriverMerge:
    def test_columns_added_without_changing_row_count(self):
        laps = pd.DataFrame(
            {
                "driver_number": [1, 1, 2],
                "lap_number": [1, 2, 1],
                "name_acronym": ["OLD", "OLD", "OLD"],
            }
        )
        drivers = pd.DataFrame(
            {
                "driver_number": [1, 2],
                "name_acronym": ["AAA", "BBB"],
                "full_name": ["A Driver", "B Driver"],
                "team_name": ["Team A", "Team B"],
                "team_colour": ["FF0000", "00FF00"],
            }
        )
        result = merge_driver_info(laps, drivers)
        assert len(result) == 3
        assert result.loc[result["driver_number"] == 1, "name_acronym"].iloc[0] == "AAA"
        assert result["name_acronym"].isna().sum() == 0

    def test_missing_driver_info_gets_placeholder(self):
        laps = pd.DataFrame({"driver_number": [1], "lap_number": [1]})
        result = merge_driver_info(laps, pd.DataFrame())
        assert result["name_acronym"].iloc[0] == "UNKNOWN"


def test_race_label_and_driver_lookup(synthetic_race):
    assert synthetic_race.label == "2024 Testland GP"
    options = synthetic_race.driver_options()
    assert len(options) == 4
    number = synthetic_race.driver_number_from_label(options[0])
    assert number == 1


def test_unknown_driver_label_raises(synthetic_race):
    with pytest.raises(KeyError):
        synthetic_race.driver_number_from_label("ZZZ - Nobody")


def test_clean_laps_exclude_pit_laps(synthetic_race):
    assert not synthetic_race.laps["is_pit_in"].any()
    assert not synthetic_race.laps["is_pit_out"].any()
