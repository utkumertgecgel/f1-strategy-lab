"""Monte Carlo pit strategy simulator.

The model is deliberately small and explainable:

    lap_time(lap) = base(compound) + degradation(tyre_life) + fuel(lap) + noise

A strategy is an ordered list of stints. The simulator draws degradation
strength, pit-stop execution and (optionally) a safety car from realistic
distributions, runs thousands of races and reports the *distribution* of the
total race time for every candidate strategy.

That distribution -- not a single number -- is the interesting part: it lets us
say "this plan is 1.2 s slower on average but has a much shorter tail", which is
exactly how a real pit wall reasons.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from .degradation import CompoundPace
from .race_data import FUEL_EFFECT_S_PER_KG, TOTAL_FUEL_KG

# Extra time lost per lap behind the safety car (slow pace while queued up).
SC_LAP_PENALTY = 12.0


@dataclass(frozen=True)
class Strategy:
    """A stint plan: compounds used, with the lap number of every stop."""

    compounds: tuple[str, ...]
    pit_laps: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.compounds) != len(self.pit_laps) + 1:
            raise ValueError("A strategy needs exactly one more compound than pit laps")

    @property
    def stops(self) -> int:
        return len(self.pit_laps)

    @property
    def name(self) -> str:
        parts = [self.compounds[0]]
        for lap, compound in zip(self.pit_laps, self.compounds[1:], strict=True):
            parts.append(f"L{lap}->{compound}")
        return " ".join(parts)

    @property
    def pretty_name(self) -> str:
        """Same plan with arrow glyphs, for the web UI only."""
        parts = [self.compounds[0]]
        for lap, compound in zip(self.pit_laps, self.compounds[1:], strict=True):
            parts.append(f"L{lap} \u2192 {compound}")
        return " ".join(parts)

    def stint_lengths(self, total_laps: int) -> list[int]:
        edges = [0, *self.pit_laps, total_laps]
        return [edges[i + 1] - edges[i] for i in range(len(edges) - 1)]

    def is_valid(self, total_laps: int, min_stint: int = 5) -> bool:
        if not self.pit_laps:
            return False
        if any(not (0 < lap < total_laps) for lap in self.pit_laps):
            return False
        if list(self.pit_laps) != sorted(self.pit_laps):
            return False
        if len(set(self.pit_laps)) != len(self.pit_laps):
            return False
        return all(length >= min_stint for length in self.stint_lengths(total_laps))


@dataclass
class SimConfig:
    total_laps: int
    pit_loss: float = 22.0
    n_sims: int = 2000
    deg_noise: float = 0.18  # multiplicative noise on the degradation term
    pit_noise: float = 1.5  # per-stop standard deviation, seconds
    sc_probability: float = 0.0  # per-lap probability of a safety car
    sc_pit_discount: float = 0.55  # pit-loss multiplier while the SC is out
    fuel_effect: float = FUEL_EFFECT_S_PER_KG
    total_fuel: float = TOTAL_FUEL_KG
    seed: int = 42


@dataclass
class SimResult:
    strategy: Strategy
    times: np.ndarray
    mean: float
    median: float
    p05: float
    p95: float

    @property
    def std(self) -> float:
        return float(np.std(self.times))


def fuel_correction(lap: int, config: SimConfig) -> float:
    """Seconds added to a lap because of the fuel still on board."""
    remaining = max(config.total_fuel * (1.0 - (lap - 1) / max(config.total_laps, 1)), 0.0)
    return config.fuel_effect * remaining


def simulate(strategy: Strategy, paces: dict[str, CompoundPace], config: SimConfig) -> SimResult:
    """Run the Monte Carlo for a single strategy."""
    if not paces:
        raise ValueError("No compound pace models available")
    missing = [c for c in strategy.compounds if c not in paces]
    if missing:
        raise ValueError(f"No pace model for compound(s): {', '.join(missing)}")

    rng = np.random.default_rng(config.seed)
    n = config.n_sims

    # --- randomness, drawn once so all strategies see the same "universe" ---
    deg_noise = rng.normal(1.0, config.deg_noise, size=n)
    pit_extra = rng.normal(0.0, config.pit_noise, size=(n, max(strategy.stops, 1)))
    if config.sc_probability > 0:
        sc_hits = rng.random((n, config.total_laps)) < config.sc_probability
    else:
        sc_hits = np.zeros((n, config.total_laps), dtype=bool)

    lengths = strategy.stint_lengths(config.total_laps)
    totals = np.zeros(n)
    lap_cursor = 1  # absolute lap number of the first lap in the current stint

    for stint_index, (compound, length) in enumerate(zip(strategy.compounds, lengths, strict=True)):
        pace = paces[compound]

        life = np.arange(1, length + 1, dtype=float)
        base_deg = pace.deg_linear * life + pace.deg_quad * life**2  # (length,)
        absolute_laps = lap_cursor + life - 1

        fuel = np.array([fuel_correction(int(lap), config) for lap in absolute_laps])

        # (n_sims, length)
        segment = pace.base_lap + base_deg[None, :] * deg_noise[:, None] + fuel[None, :]

        sc_slice = sc_hits[:, lap_cursor - 1 : lap_cursor - 1 + length]
        segment = segment + sc_slice * SC_LAP_PENALTY

        if stint_index < strategy.stops:
            stop_index = length - 1
            under_sc = sc_hits[:, lap_cursor + length - 2]
            discount = np.where(under_sc, config.sc_pit_discount, 1.0)
            segment[:, stop_index] += (config.pit_loss + pit_extra[:, stint_index]) * discount

        totals += segment.sum(axis=1)
        lap_cursor += length

    return SimResult(
        strategy=strategy,
        times=totals,
        mean=float(np.mean(totals)),
        median=float(np.median(totals)),
        p05=float(np.percentile(totals, 5)),
        p95=float(np.percentile(totals, 95)),
    )


def candidate_strategies(
    available: list[str],
    total_laps: int,
    max_stops: int = 2,
    min_stint: int = 5,
    step: int = 2,
) -> list[Strategy]:
    """Enumerate plausible strategies for the given compounds.

    ``step`` keeps the grid sane: pit laps are only considered every ``step``
    laps, and the first/last 10-18% of the race is excluded.
    """
    if not available or total_laps < 2 * min_stint:
        return []

    earliest = max(min_stint, int(round(total_laps * 0.10)))
    latest = min(total_laps - min_stint, int(round(total_laps * 0.82)))
    if latest <= earliest:
        return []
    pit_laps = list(range(earliest, latest + 1, max(step, 1)))

    strategies: list[Strategy] = []
    for stops in range(1, max_stops + 1):
        if stops == 1:
            for lap in pit_laps:
                for compounds in product(available, repeat=2):
                    strategies.append(Strategy(compounds=tuple(compounds), pit_laps=(lap,)))
        else:
            for i, first in enumerate(pit_laps):
                for second in pit_laps[i:]:
                    if second - first < min_stint:
                        continue
                    if total_laps - second < min_stint:
                        continue
                    for compounds in product(available, repeat=3):
                        strategies.append(
                            Strategy(compounds=tuple(compounds), pit_laps=(first, second))
                        )

    seen: set[tuple] = set()
    unique: list[Strategy] = []
    for strategy in strategies:
        if not strategy.is_valid(total_laps, min_stint=min_stint):
            continue
        key = (strategy.compounds, strategy.pit_laps)
        if key in seen:
            continue
        seen.add(key)
        unique.append(strategy)
    return unique


def rank_strategies(
    strategies: list[Strategy],
    paces: dict[str, CompoundPace],
    config: SimConfig,
    top_n: int = 12,
) -> tuple[pd.DataFrame, dict[str, SimResult]]:
    """Simulate every strategy; return a ranked table plus the raw results."""
    results: dict[str, SimResult] = {}
    rows = []
    for strategy in strategies:
        try:
            result = simulate(strategy, paces, config)
        except ValueError:
            continue
        results[strategy.name] = result
        rows.append(
            {
                "strategy": strategy.name,
                "stops": strategy.stops,
                "compounds": " / ".join(strategy.compounds),
                "pit_laps": ", ".join(f"L{lap}" for lap in strategy.pit_laps),
                "mean": result.mean,
                "median": result.median,
                "p05": result.p05,
                "p95": result.p95,
                "std": result.std,
            }
        )

    table = pd.DataFrame(rows)
    if table.empty:
        return table, results

    best = table["mean"].min()
    table["gap_to_best"] = table["mean"] - best

    # Win probability: share of simulations where this plan is the fastest.
    names = table["strategy"].tolist()
    stacks = np.vstack([results[name].times for name in names])
    winners = stacks.argmin(axis=0)
    table["win_prob"] = [float(np.mean(winners == i)) for i in range(len(names))]

    table = table.sort_values("mean").reset_index(drop=True)
    return table.head(top_n), results


def strategy_lap_trace(
    strategy: Strategy, paces: dict[str, CompoundPace], config: SimConfig
) -> pd.DataFrame:
    """Deterministic per-lap trace of a strategy (expected physics, no noise)."""
    rows = []
    lengths = strategy.stint_lengths(config.total_laps)
    lap = 1
    for compound, length in zip(strategy.compounds, lengths, strict=True):
        pace = paces[compound]
        for life in range(1, length + 1):
            rows.append(
                {
                    "lap": lap,
                    "compound": compound,
                    "tyre_life": life,
                    "lap_time": pace.lap_time(life) + fuel_correction(lap, config),
                    "is_pit_lap": lap in strategy.pit_laps,
                }
            )
            lap += 1
    return pd.DataFrame(rows)


def actual_strategy(race, driver_number: int) -> Strategy | None:
    """Reconstruct what a driver actually did, from the stint table."""
    stints = getattr(race, "stints", pd.DataFrame())
    if stints is None or stints.empty or "stint_number" not in stints:
        return None
    driver_stints = stints[stints["driver_number"] == driver_number].sort_values("stint_number")
    if driver_stints.empty:
        return None

    compounds = tuple(str(s).upper() for s in driver_stints["compound"])
    pit_laps = tuple(int(x) for x in driver_stints["lap_end"].iloc[:-1])
    if len(compounds) != len(pit_laps) + 1:
        return None
    try:
        return Strategy(compounds=compounds, pit_laps=pit_laps)
    except ValueError:
        return None


def compare_with_actual(
    table: pd.DataFrame,
    paces: dict[str, CompoundPace],
    config: SimConfig,
    actual: Strategy | None,
) -> dict[str, float | str] | None:
    """How much time the best modelled plan would have saved vs. what happened."""
    if actual is None or table.empty:
        return None
    try:
        actual_result = simulate(actual, paces, config)
    except ValueError:
        return None
    best_mean = float(table["mean"].min())
    return {
        "actual_name": actual.name,
        "actual_mean": actual_result.mean,
        "best_mean": best_mean,
        "gain": actual_result.mean - best_mean,
    }


def strategy_box_frame(
    results: dict[str, SimResult], top_names: list[str], n: int = 800
) -> pd.DataFrame:
    """Long frame of sampled simulation times, for a box/violin plot."""
    rng = np.random.default_rng(7)
    rows = []
    for name in top_names:
        result = results.get(name)
        if result is None:
            continue
        times = result.times
        if len(times) > n:
            times = rng.choice(times, size=n, replace=False)
        for value in times:
            rows.append({"strategy": name, "total_time": float(value)})
    return pd.DataFrame(rows)
