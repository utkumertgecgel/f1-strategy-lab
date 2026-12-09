"""Shared pytest fixtures.

The tests never touch the network. They build small synthetic race objects that
mirror the real schema, so the maths is checked deterministically and the suite
stays fast enough for CI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.degradation import CompoundPace  # noqa: E402
from src.race_data import RaceData  # noqa: E402


@pytest.fixture
def cache_dir(tmp_path_factory) -> Path:
    """A throwaway cache directory for the OpenF1 client tests.

    Uses pytest's own ``tmp_path_factory`` when it works, and falls back to a
    directory inside the repo when the OS temp area is restricted (containers and
    sandboxes frequently forbid writes there).
    """
    try:
        return tmp_path_factory.mktemp("openf1-cache")
    except (PermissionError, OSError):
        import uuid

        path = Path(__file__).resolve().parents[1] / ".test_cache" / uuid.uuid4().hex[:8]
        path.mkdir(parents=True, exist_ok=True)
        return path


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(2024)


@pytest.fixture
def simple_paces() -> dict[str, CompoundPace]:
    """Three compounds with known, easily-checked characteristics."""
    return {
        "SOFT": CompoundPace(
            "SOFT", base_lap=90.0, deg_linear=0.10, deg_quad=0.0, n_laps=40, rmse=0.2
        ),
        "MEDIUM": CompoundPace(
            "MEDIUM", base_lap=90.5, deg_linear=0.06, deg_quad=0.0, n_laps=80, rmse=0.2
        ),
        "HARD": CompoundPace(
            "HARD", base_lap=91.0, deg_linear=0.03, deg_quad=0.0, n_laps=80, rmse=0.2
        ),
    }


@pytest.fixture
def synthetic_race(simple_paces) -> RaceData:
    """A 57-lap race with 4 drivers on two stints each."""
    total_laps = 57
    rows = []
    drivers = [
        (1, "AAA", "Team Alpha"),
        (2, "BBB", "Team Beta"),
        (3, "CCC", "Team Gamma"),
        (4, "DDD", "Team Delta"),
    ]
    for driver, acronym, team in drivers:
        for lap in range(1, total_laps + 1):
            stint = 1 if lap <= 30 else 2
            compound = "MEDIUM" if stint == 1 else "HARD"
            life = lap if stint == 1 else lap - 30
            pace = simple_paces[compound]
            rows.append(
                {
                    "driver_number": driver,
                    "name_acronym": acronym,
                    "full_name": f"Driver {acronym}",
                    "team_name": team,
                    "team_colour": "FF0000",
                    "lap_number": lap,
                    "compound": compound,
                    "stint_number": stint,
                    "tyre_life": float(life),
                    "lap_duration": 91.5 + pace.deg_linear * life,
                    "lap_time_corr": 91.0 + pace.deg_linear * life,
                    "lap_fraction": lap / total_laps,
                    "track_temperature": 30.0,
                    "is_sc_lap": False,
                    "is_pit_in": lap == 30,
                    "is_pit_out": lap == 31,
                    "is_pit_out_lap": lap == 31,
                    "session_key": 1,
                }
            )

    laps = pd.DataFrame(rows)
    clean = laps[(~laps["is_pit_in"]) & (~laps["is_pit_out"])].copy()
    drivers_frame = laps[
        ["driver_number", "name_acronym", "full_name", "team_name", "team_colour"]
    ].drop_duplicates(subset="driver_number")

    stints = pd.DataFrame(
        [
            {
                "driver_number": driver,
                "stint_number": stint,
                "lap_start": 1 if stint == 1 else 31,
                "lap_end": 30 if stint == 1 else total_laps,
                "compound": "MEDIUM" if stint == 1 else "HARD",
                "tyre_age_at_start": 0,
            }
            for driver, _, _ in drivers
            for stint in (1, 2)
        ]
    )

    return RaceData(
        session={"session_key": 1, "year": 2024, "location": "Testland"},
        drivers=drivers_frame,
        laps=clean.reset_index(drop=True),
        laps_all=laps,
        stints=stints,
        sc_windows=pd.DataFrame(columns=["start", "end", "kind"]),
        pit_loss=21.0,
        n_laps=total_laps,
    )
