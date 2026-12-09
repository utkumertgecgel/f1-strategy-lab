"""Download and cache the races used by the app.

Usage:
    python -m scripts.prepare_data            # the curated demo races
    python -m scripts.prepare_data --year 2024 --all
    python -m scripts.prepare_data --list
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make ``python -m scripts.prepare_data`` work from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CACHE_DIR, DEMO_RACES  # noqa: E402
from src.openf1 import OpenF1Client, OpenF1Error  # noqa: E402
from src.race_data import load_race  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Warm the OpenF1 cache for the app.")
    parser.add_argument("--year", type=int, default=None, help="Season to fetch")
    parser.add_argument("--all", action="store_true", help="Fetch every race of the season")
    parser.add_argument("--list", action="store_true", help="Only list race sessions")
    parser.add_argument("--sleep", type=float, default=1.0, help="Pause between races (s)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    client = OpenF1Client(cache_dir=CACHE_DIR)

    if args.year:
        sessions = client.race_sessions(args.year)
        if not args.all:
            sessions = sessions[:1]
    else:
        cached = {label for _, label in DEMO_RACES}
        targets = {}
        for year, location in DEMO_RACES:
            targets[(year, location)] = None
        sessions = []
        for year in sorted({y for y, _ in DEMO_RACES}):
            for session in client.race_sessions(year):
                place = session.get("location") or session.get("circuit_short_name")
                if (year, place) in targets and place in cached:
                    sessions.append(session)

    if args.list or not sessions:
        for session in sessions:
            print(f"{session['year']} {session['location']:<20} key={session['session_key']}")
        return 0

    ok, failed = 0, 0
    for session in sessions:
        place = session.get("location") or session.get("circuit_short_name")
        print(f"→ {session['year']} {place} (session_key={session['session_key']})")
        started = time.time()
        try:
            race = load_race(client, session)
        except (OpenF1Error, ValueError) as exc:
            failed += 1
            print(f"   skipped: {exc}")
            continue
        print(
            f"   ok: {len(race.laps)} clean laps, {race.n_laps} laps, "
            f"pit loss {race.pit_loss:.1f}s, {len(race.sc_windows)} SC windows "
            f"({time.time() - started:.1f}s)"
        )
        ok += 1
        time.sleep(max(args.sleep, 0))

    print(f"\ndone: {ok} races cached, {failed} skipped")
    return 0 if ok or failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
