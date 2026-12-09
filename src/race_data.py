"""Build a clean, model-ready race dataset from OpenF1 endpoints.

The heavy lifting that makes the downstream ML honest happens here:

1. stint / tyre-life reconstruction
2. a fuel-load correction so late-race laps are comparable with early ones
3. safety-car / red-flag lap exclusion
4. outlier rejection (MAD based, per driver-stint)
5. an empirical pit-loss estimate from the pit-in / pit-out laps
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .openf1 import OpenF1Client

COMPOUND_COLORS = {
    "SOFT": "#E8002D",
    "MEDIUM": "#FFD400",
    "HARD": "#F2F2F2",
    "INTERMEDIATE": "#39B54A",
    "WET": "#0067FF",
    "UNKNOWN": "#8C8C8C",
}
COMPOUND_ORDER = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]

# Approximate fuel model: a modern car starts with ~110 kg of fuel and burns it
# roughly linearly across the race. Fuel effect on lap time is ~0.03 s/kg.
TOTAL_FUEL_KG = 110.0
FUEL_EFFECT_S_PER_KG = 0.030

# Added to OpenF1's pit-lane duration to approximate the total pit loss
# (entry + 80 km/h limiter + exit acceleration vs. staying on track).
PIT_ENTRY_EXIT_DELTA = 3.0

DRIVER_COLUMNS = ["driver_number", "name_acronym", "full_name", "team_name", "team_colour"]

SC_START_MARKERS = (
    "SAFETY CAR DEPLOYED",
    "VIRTUAL SAFETY CAR DEPLOYED",
    "RED FLAG",
)
SC_END_MARKERS = (
    "SAFETY CAR IN THIS LAP",
    "VIRTUAL SAFETY CAR ENDING",
    "TRACK CLEAR",
    "GREEN LIGHT",
    "RACE WILL RESUME",
    "SESSION WILL RESUME",
)


@dataclass
class RaceData:
    """Everything the app and the models need for one race."""

    session: dict[str, Any]
    drivers: pd.DataFrame
    laps: pd.DataFrame  # cleaned green-flag laps used for modelling
    laps_all: pd.DataFrame  # every lap with metadata, before cleaning
    stints: pd.DataFrame
    sc_windows: pd.DataFrame
    pit_loss: float
    n_laps: int
    compound_models: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        year = self.session.get("year", "")
        place = self.session.get("location") or self.session.get("circuit_short_name", "")
        return f"{year} {place} GP"

    def driver_options(self) -> list[str]:
        if self.drivers.empty:
            return []
        rows = self.drivers.sort_values("driver_number")
        return [f"{r.name_acronym} - {r.full_name} ({r.team_name})" for r in rows.itertuples()]

    def driver_number_from_label(self, label: str) -> int:
        acronym = label.split(" - ")[0].strip()
        row = self.drivers[self.drivers["name_acronym"] == acronym]
        if row.empty:
            raise KeyError(f"Unknown driver label: {label!r}")
        return int(row.iloc[0]["driver_number"])


# --------------------------------------------------------------------- helpers
def _to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _utc(values: pd.Series) -> pd.Series:
    """Parse OpenF1 timestamps that mix with/without microseconds."""
    return pd.to_datetime(values, utc=True, format="ISO8601")


def _mad_outliers(values: pd.Series, k: float = 3.0) -> pd.Series:
    """True for rows that are more than ``k`` scaled MADs from the median."""
    median = values.median()
    mad = (values - median).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return pd.Series(False, index=values.index)
    scaled = 1.4826 * mad
    return (values - median).abs() > k * scaled


def sc_windows(race_control: pd.DataFrame) -> pd.DataFrame:
    """Derive safety-car / VSC / red-flag time windows from race control."""
    cols = ["start", "end", "kind"]
    if race_control.empty or "date" not in race_control.columns:
        return pd.DataFrame(columns=cols)

    rows = race_control.copy()
    rows["date"] = _utc(rows["date"])
    rows["message"] = rows["message"].fillna("").astype(str).str.upper()
    rows = rows.sort_values("date")

    windows: list[dict[str, Any]] = []
    open_at: pd.Timestamp | None = None
    open_kind = ""
    for row in rows.itertuples():
        message = row.message
        if open_at is None and any(marker in message for marker in SC_START_MARKERS):
            open_at = row.date
            open_kind = "RED" if "RED FLAG" in message else "SC"
        elif open_at is not None and any(marker in message for marker in SC_END_MARKERS):
            windows.append({"start": open_at, "end": row.date, "kind": open_kind})
            open_at = None
    if open_at is not None:
        windows.append(
            {
                "start": open_at,
                "end": open_at + pd.Timedelta(value=5, unit="min"),
                "kind": open_kind,
            }
        )
    return pd.DataFrame(windows, columns=cols)


STINT_FALLBACK = {
    "stint_number": 1,
    "compound": "UNKNOWN",
    "tyre_life": np.nan,
    "is_pit_in": False,
    "is_pit_out": False,
}


def attach_stints(laps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Add stint number, compound, tyre life and pit in/out flags to laps."""
    if laps.empty:
        out = laps.copy()
        for column, default in STINT_FALLBACK.items():
            out[column] = default
        return out
    if stints.empty or "compound" not in stints.columns:
        out = laps.copy()
        for column, default in STINT_FALLBACK.items():
            out[column] = default
        return out

    st = stints.copy()
    st["stint_number"] = pd.to_numeric(st["stint_number"], errors="coerce").fillna(1).astype(int)
    st["lap_start"] = pd.to_numeric(st["lap_start"], errors="coerce")
    st["lap_end"] = pd.to_numeric(st["lap_end"], errors="coerce")
    st["tyre_age_at_start"] = pd.to_numeric(st.get("tyre_age_at_start", 0), errors="coerce").fillna(
        0
    )
    st = st.dropna(subset=["lap_start", "lap_end"])
    st["max_stint"] = st.groupby("driver_number")["stint_number"].transform("max")
    st["min_stint"] = st.groupby("driver_number")["stint_number"].transform("min")

    pieces = []
    for stint in st.itertuples():
        mask = (laps["driver_number"] == stint.driver_number) & laps["lap_number"].between(
            stint.lap_start, stint.lap_end
        )
        chunk = laps.loc[mask].copy()
        if chunk.empty:
            continue
        chunk["stint_number"] = int(stint.stint_number)
        chunk["compound"] = str(stint.compound).upper()
        chunk["tyre_life"] = stint.tyre_age_at_start + (chunk["lap_number"] - stint.lap_start + 1)
        chunk["is_pit_in"] = (chunk["lap_number"] == stint.lap_end) & (
            stint.stint_number < stint.max_stint
        )
        chunk["is_pit_out"] = (chunk["lap_number"] == stint.lap_start) & (
            stint.stint_number > stint.min_stint
        )
        pieces.append(chunk)

    if not pieces:
        out = laps.copy()
        for column, default in STINT_FALLBACK.items():
            out[column] = default
        return out

    out = pd.concat(pieces, ignore_index=True)
    return out.drop_duplicates(subset=["driver_number", "lap_number"], keep="first")


def merge_weather(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Attach the most recent weather observation to every lap (as-of join)."""
    if weather.empty or laps.empty:
        for column in ("air_temperature", "track_temperature", "rainfall"):
            if column not in laps.columns:
                laps[column] = np.nan
        return laps

    w = weather.copy()
    w["date"] = _utc(w["date"])
    keep = [c for c in ("date", "air_temperature", "track_temperature", "rainfall") if c in w]
    w = w[keep].sort_values("date").drop_duplicates(subset="date")

    left = laps.sort_values("date_start")
    merged = pd.merge_asof(left, w, left_on="date_start", right_on="date", direction="backward")
    return merged.drop(columns=["date"], errors="ignore")


def merge_driver_info(laps: pd.DataFrame, drivers: pd.DataFrame) -> pd.DataFrame:
    """Left-join acronym / team / colour onto lap rows without touching row order."""
    if drivers.empty:
        for column in DRIVER_COLUMNS[1:]:
            if column not in laps.columns:
                laps[column] = "UNKNOWN"
        return laps

    info = drivers.drop_duplicates(subset="driver_number")[DRIVER_COLUMNS].copy()
    info["team_colour"] = info["team_colour"].fillna("888888").astype(str)

    existing = [c for c in DRIVER_COLUMNS[1:] if c in laps.columns]
    out = laps.drop(columns=existing, errors="ignore")
    return out.merge(info, on="driver_number", how="left")


def estimate_pit_loss(
    laps_all: pd.DataFrame, pits: pd.DataFrame | None = None, default: float = 21.0
) -> float:
    """Empirical pit loss in seconds.

    OpenF1 reports ``lap_duration`` *excluding* pit-lane time (the out-lap carries
    the out-lane portion), so a naive (in-lap + out-lap) / 2 underestimates the
    loss badly. The ``pit`` endpoint's ``lane_duration`` is the time actually
    spent in the pit lane; adding a fixed allowance for the entry/exit speed
    delta gives a pit loss that matches broadcast numbers.
    """
    if pits is not None and not pits.empty and "lane_duration" in pits.columns:
        lane = pd.to_numeric(pits["lane_duration"], errors="coerce").dropna()
        if len(lane) >= 3:
            return float(np.clip(lane.median() + PIT_ENTRY_EXIT_DELTA, 12.0, 40.0))

    needed = {"is_pit_out", "lap_duration", "driver_number"}
    if laps_all.empty or not needed.issubset(laps_all.columns):
        return default

    sc = laps_all.get("is_sc_lap", False)
    clean = laps_all[
        (~laps_all["is_pit_out"])
        & (laps_all["lap_number"] > 1)
        & (~sc)
        & laps_all["lap_duration"].notna()
    ]
    if clean.empty:
        return default

    reference = clean.groupby("driver_number")["lap_duration"].median()
    losses = []
    for driver, group in laps_all.groupby("driver_number"):
        base = reference.get(driver)
        if base is None or not np.isfinite(base):
            continue
        out_laps = group.loc[group["is_pit_out"], "lap_duration"]
        if out_laps.empty or not np.isfinite(out_laps.median()):
            continue
        losses.append(float(out_laps.median()) - float(base))

    if not losses:
        return default
    value = float(np.median(losses)) + PIT_ENTRY_EXIT_DELTA
    if not np.isfinite(value):
        return default
    return float(np.clip(value, 12.0, 40.0))


# ---------------------------------------------------------------------- loader
def load_race(client: OpenF1Client, session: dict[str, Any]) -> RaceData:
    """Fetch one race session and return a cleaned :class:`RaceData`."""
    key = int(session["session_key"])

    raw_laps = _to_frame(client.get("laps", session_key=key))
    if raw_laps.empty:
        raise ValueError(
            "OpenF1 returned no lap data for this session. Pick another race "
            "(cancelled or very new sessions may be incomplete)."
        )

    stints = _to_frame(client.get("stints", session_key=key))
    drivers = _to_frame(client.get("drivers", session_key=key))
    race_control = _to_frame(client.get("race_control", session_key=key))
    weather = _to_frame(client.get("weather", session_key=key))
    pits = _to_frame(client.get("pit", session_key=key))

    laps = raw_laps.copy()
    laps = laps[laps["lap_duration"].notna() | laps["date_start"].notna()].copy()
    laps["driver_number"] = laps["driver_number"].astype(int)
    laps["lap_number"] = laps["lap_number"].astype(int)
    laps["lap_duration"] = pd.to_numeric(laps["lap_duration"], errors="coerce")
    laps["date_start"] = _utc(laps["date_start"])
    laps["is_pit_out_lap"] = (
        laps.get("is_pit_out_lap", pd.Series(False, index=laps.index)).fillna(False).astype(bool)
    )

    if not stints.empty and "compound" in stints.columns:
        stints["compound"] = stints["compound"].fillna("UNKNOWN").astype(str).str.upper()

    laps = attach_stints(laps, stints)
    laps = merge_weather(laps, weather)
    laps = merge_driver_info(laps, drivers)

    n_laps = int(laps["lap_number"].max()) if not laps.empty else 0

    windows = sc_windows(race_control)
    is_sc = pd.Series(False, index=laps.index)
    if not windows.empty:
        for window in windows.itertuples():
            is_sc |= laps["date_start"].between(window.start, window.end)
    laps["is_sc_lap"] = is_sc

    # Fuel correction: fuel on board at the start of lap n.
    fuel_on_board = TOTAL_FUEL_KG * (1.0 - (laps["lap_number"] - 1) / max(n_laps, 1))
    laps["fuel_kg"] = fuel_on_board.clip(lower=0.0)
    laps["lap_time_corr"] = laps["lap_duration"] - FUEL_EFFECT_S_PER_KG * laps["fuel_kg"]
    laps["lap_fraction"] = laps["lap_number"] / max(n_laps, 1)

    pit_loss = estimate_pit_loss(laps, pits)

    # ------------------------------------------------------------- cleaning
    clean = laps[
        laps["lap_duration"].notna()
        & (~laps["is_pit_in"])
        & (~laps["is_pit_out"])
        & (~laps["is_sc_lap"])
        & (laps["lap_number"] > 1)
    ].copy()

    if not clean.empty:
        driver_median = clean.groupby("driver_number")["lap_duration"].transform("median")
        clean = clean[clean["lap_duration"] <= 1.4 * driver_median]

        outlier = clean.groupby(["driver_number", "stint_number"])["lap_time_corr"].transform(
            _mad_outliers
        )
        clean = clean[~outlier.fillna(False)]

    return RaceData(
        session=session,
        drivers=drivers,
        laps=clean.reset_index(drop=True),
        laps_all=laps.reset_index(drop=True),
        stints=stints,
        sc_windows=windows,
        pit_loss=pit_loss,
        n_laps=n_laps,
    )
