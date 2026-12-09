"""Shared app-level settings and cached data access.

Streamlit caches aggressively here on purpose: a race session costs several
API calls, so a race is downloaded once and reused for the whole session.
"""

from __future__ import annotations

from pathlib import Path

DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "raw"
MODEL_DIR = DATA_DIR / "models"

# Races that are complete, clean and interesting for strategy work. Keeping an
# explicit list keeps the demo fast and reproducible; the CLI can fetch others.
DEMO_RACES: list[tuple[int, str]] = [
    (2024, "Sakhir"),
    (2024, "Melbourne"),
    (2024, "Spielberg"),
    (2024, "Silverstone"),
    (2024, "Spa-Francorchamps"),
    (2024, "Monza"),
    (2024, "Marina Bay"),
    (2024, "Las Vegas"),
    (2023, "Sakhir"),
    (2023, "Silverstone"),
]

APP_TITLE = "F1 Strategy Lab"
APP_TAGLINE = "Tyre degradation modelling & Monte Carlo pit strategy simulation"

TEAM_COLOR_FALLBACK = "#8C8C8C"
