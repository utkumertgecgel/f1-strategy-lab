"""Small, disk-cached client for the public OpenF1 API.

Only the endpoints that are freely readable without an F1 account are used:
sessions, drivers, laps, stints, pit, race_control and weather.

Docs: https://openf1.org/
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import requests

BASE_URL = "https://api.openf1.org/v1"
DEFAULT_CACHE_DIR = Path("data/raw")

# Endpoints we depend on. Kept as a whitelist so a typo cannot silently
# produce an empty dataset somewhere downstream.
ALLOWED_ENDPOINTS = {
    "sessions",
    "meetings",
    "drivers",
    "laps",
    "stints",
    "pit",
    "race_control",
    "weather",
}


class OpenF1Error(RuntimeError):
    """Raised when the API cannot be reached or returns an unusable payload."""


class OpenF1Client:
    """Cached OpenF1 client.

    Every (endpoint, params) pair is cached as JSON under ``cache_dir``. The
    cache is what makes the Streamlit app fast on repeat visits and lets the
    project work offline once a race has been fetched once.
    """

    def __init__(
        self,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        timeout: int = 60,
        max_retries: int = 3,
        session: requests.Session | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", "f1-strategy-lab/0.1")

    # ------------------------------------------------------------------ public
    def get(self, endpoint: str, **params: Any) -> list[dict[str, Any]]:
        """Fetch rows from ``endpoint``. Missing rows return an empty list."""
        if endpoint not in ALLOWED_ENDPOINTS:
            raise ValueError(f"Unsupported OpenF1 endpoint: {endpoint!r}")
        clean_params = {k: v for k, v in params.items() if v is not None}
        path = self._cache_path(endpoint, clean_params)

        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)

        payload = self._request(endpoint, clean_params)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        tmp.replace(path)
        return payload

    def race_sessions(self, year: int) -> list[dict[str, Any]]:
        """All race sessions of a season, in calendar order."""
        rows = self.get("sessions", year=year, session_name="Race")
        rows = [r for r in rows if not r.get("is_cancelled")]
        return sorted(rows, key=lambda r: r["date_start"])

    # ----------------------------------------------------------------- private
    def _cache_path(self, endpoint: str, params: dict[str, Any]) -> Path:
        blob = json.dumps(params, sort_keys=True, default=str)
        digest = hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]
        slug = "_".join(f"{k}-{v}" for k, v in sorted(params.items()) if k != "session_key")
        slug = "".join(ch if ch.isalnum() or ch in "-_" else "" for ch in slug)[:60]
        name = f"{slug}_{digest}.json" if slug else f"{digest}.json"
        return self.cache_dir / endpoint / name

    def _request(self, endpoint: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        url = f"{BASE_URL}/{endpoint}"
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:  # network hiccup
                last_error = exc
                time.sleep(min(2**attempt, 8))
                continue

            if response.status_code == 429 or response.status_code >= 500:
                last_error = OpenF1Error(f"{endpoint}: HTTP {response.status_code} from OpenF1")
                time.sleep(min(2**attempt, 10))
                continue
            if response.status_code != 200:
                raise OpenF1Error(
                    f"{endpoint}: HTTP {response.status_code} - {response.text[:200]}"
                )

            try:
                data = response.json()
            except ValueError as exc:
                raise OpenF1Error(f"{endpoint}: response was not JSON") from exc
            if not isinstance(data, list):
                raise OpenF1Error(f"{endpoint}: expected a list, got {type(data).__name__}")
            return data

        raise OpenF1Error(
            f"{endpoint}: giving up after {self.max_retries} attempts"
        ) from last_error
