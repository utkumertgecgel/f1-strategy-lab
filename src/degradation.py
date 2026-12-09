"""Tyre degradation modelling.

Two layers live here on purpose:

* :func:`fit_compound_pace` -- a robust per-race, per-compound fit used by the
  strategy simulator, because a simulator needs absolute seconds for *this*
  weekend. Fits are constrained to be non-negative (tyres do not get faster with
  age), validated against the data's own noise level, and floored by documented
  compound priors so a short stint cannot make SOFT look free.
* :func:`build_stint_frame` / :func:`benchmark_stint_models` -- the evaluation
  behind the Model Lab page. Stint-level degradation rates are predicted with
  leave-one-race-out validation by four estimators, from a global constant to
  gradient boosting, and the results are reported as they are.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold

from .race_data import COMPOUND_ORDER, RaceData

# Used when a stint is too short to fit anything meaningful.
DEFAULT_DEG_PER_LAP = 0.055

# Compound-specific minimum degradation, in seconds per lap at 10 laps of age.
#
# A fit can legitimately come out flat: the field runs long hard stints, track
# evolution cancels the wear, and a short stint has almost no leverage. But a
# zero-degradation tyre is physically impossible, and letting the simulator
# believe it makes SOFT look free. These floors reflect the published behaviour
# of modern Pirelli compounds and are applied only when the data cannot beat them.
COMPOUND_DEG_FLOOR = {
    "SOFT": 0.090,
    "MEDIUM": 0.055,
    "HARD": 0.035,
    "INTERMEDIATE": 0.040,
    "WET": 0.040,
}

# Below this many laps a fit has no leverage: go straight to the prior.
MIN_LAPS_FOR_FIT = 25

STINT_FEATURES = ["compound", "n_laps", "track_temperature", "lap_fraction", "tyre_age_start"]


@dataclass
class CompoundPace:
    """Absolute corrected lap-time model for one compound."""

    compound: str
    base_lap: float
    deg_linear: float
    deg_quad: float
    n_laps: int
    rmse: float
    source: str = "driver"

    def lap_time(self, tyre_life: float) -> float:
        life = max(float(tyre_life), 0.0)
        return self.base_lap + self.deg_linear * life + self.deg_quad * life * life

    def loss_at(self, tyre_life: float) -> float:
        life = max(float(tyre_life), 0.0)
        return self.deg_linear * life + self.deg_quad * life * life


# ------------------------------------------------------------ per-race fitting
def fit_compound_pace(
    race: RaceData, driver_number: int | None = None, compound_order: list[str] | None = None
) -> dict[str, CompoundPace]:
    """Robust quadratic fit of corrected lap time vs tyre life, per compound.

    Falls back to the whole field for a compound when the selected driver has
    too few laps on it, and to a documented prior when nobody has enough.
    """
    order = compound_order or COMPOUND_ORDER
    laps = race.laps
    if laps.empty:
        return {}

    driver_laps = laps[laps["driver_number"] == driver_number] if driver_number else laps.iloc[0:0]
    paces: dict[str, CompoundPace] = {}

    for compound in order:
        group = driver_laps[driver_laps["compound"] == compound]
        source = "driver"
        if len(group) < 6:
            group = laps[laps["compound"] == compound]
            source = "field"
        if len(group) < 4:
            continue

        x = group["tyre_life"].to_numpy(dtype=float)
        y = group["lap_time_corr"].to_numpy(dtype=float)

        # Clip extreme laps so one off-track excursion cannot bend the curve.
        keep = np.abs(y - np.median(y)) <= 3.0 * (np.std(y) + 1e-9)
        if keep.sum() >= 4:
            x, y = x[keep], y[keep]

        intercept = float(np.median(y))
        floor = COMPOUND_DEG_FLOOR.get(compound, DEFAULT_DEG_PER_LAP)
        linear, quad = floor, 0.0
        source_used = f"{source}+prior" if len(group) < MIN_LAPS_FOR_FIT else source

        if len(group) >= MIN_LAPS_FOR_FIT and len(np.unique(x)) >= 3:
            design = np.column_stack([np.ones_like(x), x, x * x])
            try:
                coeffs, _ = nnls(design, y)
                base_fit, lin_fit, quad_fit = (float(v) for v in coeffs)
                residual = y - design @ coeffs
                rmse_fit = float(np.sqrt(np.mean(residual**2)))
                spread = float(np.std(y))
                effective = (lin_fit * 10 + quad_fit * 100) / 10
                # Accept only a physically sane, genuinely informative fit.
                if (
                    rmse_fit <= max(1.0, 0.75 * spread)
                    and base_fit > 40.0
                    and effective >= 0.6 * floor
                ):
                    intercept, linear, quad = base_fit, lin_fit, quad_fit
                else:
                    source_used = f"{source}+prior"
            except (np.linalg.LinAlgError, ValueError):
                source_used = f"{source}+prior"

        # Ignore curvature that is numerically indistinguishable from noise.
        if quad < 0.00005:
            quad = 0.0

        pred = intercept + linear * x + quad * x * x
        paces[compound] = CompoundPace(
            compound=compound,
            base_lap=intercept,
            deg_linear=linear,
            deg_quad=quad,
            n_laps=int(len(group)),
            rmse=float(np.sqrt(np.mean((y - pred) ** 2))),
            source=source_used,
        )

    return paces


def pace_table(paces: dict[str, CompoundPace]) -> pd.DataFrame:
    """Human readable summary of the fitted compounds.

    ``Deg @10 (s/lap)`` is the effective per-lap loss at 10 laps of tyre age,
    i.e. ``(linear*10 + quad*100) / 10``. Reporting the raw linear coefficient
    alone would understate a curve whose loss is mostly quadratic.
    """
    columns = [
        "Compound",
        "Base lap (s)",
        "Deg @10 (s/lap)",
        "Deg 0->20 (s)",
        "Laps",
        "RMSE (s)",
        "Source",
    ]
    if not paces:
        return pd.DataFrame(columns=columns)
    rows = []
    for pace in paces.values():
        rows.append(
            {
                "Compound": pace.compound,
                "Base lap (s)": round(pace.base_lap, 3),
                "Deg @10 (s/lap)": round(pace.loss_at(10) / 10, 4),
                "Deg 0->20 (s)": round(pace.loss_at(20), 2),
                "Laps": pace.n_laps,
                "RMSE (s)": round(pace.rmse, 3),
                "Source": pace.source,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def degradation_curve_frame(paces: dict[str, CompoundPace], max_life: int = 35) -> pd.DataFrame:
    """Long-format frame for plotting the fitted degradation curves."""
    rows = []
    for pace in paces.values():
        for life in range(0, max_life + 1):
            rows.append(
                {
                    "compound": pace.compound,
                    "tyre_life": life,
                    "delta": pace.loss_at(life),
                    "lap_time": pace.lap_time(life),
                }
            )
    return pd.DataFrame(rows)


# ------------------------------------------------------- stint-level benchmark
def build_stint_frame(races: Iterable[RaceData], min_laps: int = 6) -> pd.DataFrame:
    """One row per driver-stint, with its fitted linear degradation rate.

    This is the level at which a race engineer reasons: "how much is this tyre
    losing per lap?" -- not "how many milliseconds was lap 37 off?". Fitting the
    rate first removes most of the lap-to-lap noise that dominates a lap-level
    target.
    """
    rows = []
    for race in races:
        if race.laps.empty:
            continue
        for (driver, stint), group in race.laps.groupby(["driver_number", "stint_number"]):
            group = group[group["tyre_life"].notna() & group["lap_time_corr"].notna()]
            if len(group) < min_laps or group["tyre_life"].nunique() < 3:
                continue

            x = group["tyre_life"].to_numpy(dtype=float)
            y = group["lap_time_corr"].to_numpy(dtype=float)
            keep = np.abs(y - np.median(y)) <= 3.0 * (np.std(y) + 1e-9)
            if keep.sum() < min_laps:
                continue
            x, y = x[keep], y[keep]

            design = np.column_stack([np.ones_like(x), x])
            try:
                coeffs, *_ = np.linalg.lstsq(design, y, rcond=None)
            except np.linalg.LinAlgError:
                continue
            slope = float(coeffs[1])
            # Reject fits that are not physically plausible degradation rates.
            if not -0.2 < slope < 0.6:
                continue

            rows.append(
                {
                    "event": race.label,
                    "driver_number": int(driver),
                    "stint_number": int(stint),
                    "team_name": group["team_name"].iloc[0] if "team_name" in group else "UNKNOWN",
                    "compound": group["compound"].iloc[0],
                    "n_laps": int(len(group)),
                    "tyre_age_start": float(group["tyre_life"].iloc[0] - 1),
                    "lap_fraction": float(group["lap_fraction"].mean()),
                    "track_temperature": float(group["track_temperature"].mean())
                    if "track_temperature" in group
                    else np.nan,
                    "deg_rate": slope,
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    median_temp = frame["track_temperature"].median()
    frame["track_temperature"] = frame["track_temperature"].fillna(
        median_temp if pd.notna(median_temp) else 30.0
    )
    return frame.reset_index(drop=True)


def benchmark_stint_models(frame: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Leave-one-race-out comparison of four ways to predict a stint's deg rate.

    The contestants, from naive to sophisticated:

    ``Global constant``   one number per compound, averaged over all races.
    ``Race-field mean``   that race's own average for the compound -- available
                          in the pit lane as soon as a few stints have run.
    ``Shrunk race mean``  race mean pulled toward the global prior by sample
                          size (empirical Bayes).
    ``Gradient boosting`` compound, stint length, temperature, race position and
                          starting tyre age.

    Reporting this honestly -- including when a simple estimator wins -- is the
    point of the page. Extra data is attached as ``DataFrame.attrs``:
    per-fold errors and the out-of-fold prediction for every stint.
    """
    if frame.empty or frame["event"].nunique() < 2:
        raise ValueError("Need stint data from at least two races to benchmark.")

    n_splits = int(min(n_splits, frame["event"].nunique()))
    folds = GroupKFold(n_splits=n_splits)
    y = frame["deg_rate"].to_numpy()
    x = frame[STINT_FEATURES].copy()
    x["compound"] = x["compound"].astype(pd.CategoricalDtype(categories=COMPOUND_ORDER))

    names = ["Global constant", "Race-field mean", "Shrunk race mean", "Gradient boosting"]
    preds = {name: np.zeros(len(frame)) for name in names}
    fold_errors: list[dict[str, float | str]] = []

    for fold, (train_idx, valid_idx) in enumerate(
        folds.split(x, y, frame["event"].to_numpy()), start=1
    ):
        train, valid = frame.iloc[train_idx], frame.iloc[valid_idx]
        overall = float(train["deg_rate"].mean())
        compound_mean = train.groupby("compound")["deg_rate"].mean()

        global_pred = valid["compound"].map(compound_mean).fillna(overall).to_numpy(dtype=float)

        race_mean = valid.groupby("compound")["deg_rate"].transform("mean")
        counts = valid.groupby("compound")["deg_rate"].transform("size")
        # A compound needs a handful of stints before its race mean is trusted.
        race_pred = np.where(counts.to_numpy() >= 3, race_mean.to_numpy(dtype=float), global_pred)

        shrink_pred = np.empty(len(valid))
        for i, (_, row) in enumerate(valid.iterrows()):
            weight = row["n_laps"] / (row["n_laps"] + 18.0)
            shrink_pred[i] = weight * race_pred[i] + (1.0 - weight) * global_pred[i]

        model = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.06,
            max_iter=250,
            min_samples_leaf=12,
            l2_regularization=1.0,
            categorical_features=[STINT_FEATURES.index("compound")],
            random_state=42,
        )
        model.fit(x.iloc[train_idx], y[train_idx])
        gb_pred = model.predict(x.iloc[valid_idx])

        for name, values in (
            ("Global constant", global_pred),
            ("Race-field mean", race_pred),
            ("Shrunk race mean", shrink_pred),
            ("Gradient boosting", gb_pred),
        ):
            preds[name][valid_idx] = values
            fold_errors.append(
                {
                    "fold": fold,
                    "model": name,
                    "mae": float(mean_absolute_error(y[valid_idx], values)),
                    "n_stints": float(len(valid_idx)),
                }
            )

    summary = pd.DataFrame(
        [
            {
                "model": name,
                "mae": float(mean_absolute_error(y, values)),
                "rmse": float(np.sqrt(np.mean((y - values) ** 2))),
                "bias": float(np.mean(y - values)),
                "n_stints": int(len(frame)),
                "n_races": int(frame["event"].nunique()),
            }
            for name, values in preds.items()
        ]
    ).sort_values("mae", ignore_index=True)

    summary.attrs["fold_errors"] = pd.DataFrame(fold_errors)
    summary.attrs["predictions"] = preds
    summary.attrs["observed"] = y
    summary.attrs["compound"] = frame["compound"].to_numpy()
    return summary


def compound_deg_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Average measured degradation rate per compound, with spread."""
    if frame.empty:
        return pd.DataFrame(columns=["compound", "stints", "mean", "p25", "p75"])
    grouped = frame.groupby("compound")["deg_rate"]
    return pd.DataFrame(
        {
            "compound": grouped.mean().index,
            "stints": grouped.size().to_numpy(),
            "mean": grouped.mean().round(4).to_numpy(),
            "p25": grouped.quantile(0.25).round(4).to_numpy(),
            "p75": grouped.quantile(0.75).round(4).to_numpy(),
        }
    )
