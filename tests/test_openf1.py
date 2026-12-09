"""OpenF1 client tests: caching and error handling, without hitting the network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.openf1 import ALLOWED_ENDPOINTS, OpenF1Client, OpenF1Error


class FakeResponse:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class FakeSession:
    """Records calls and replays a scripted list of responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[tuple[str, dict]] = []
        self.headers: dict[str, str] = {}

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        if len(self.responses) == 1:
            return self.responses[0]
        return self.responses.pop(0)


def test_unsupported_endpoint_rejected(cache_dir: Path):
    client = OpenF1Client(cache_dir=cache_dir)
    with pytest.raises(ValueError):
        client.get("telemetry")


def test_allowed_endpoints_cover_what_the_app_needs():
    required = {"sessions", "drivers", "laps", "stints", "pit", "race_control", "weather"}
    assert required <= ALLOWED_ENDPOINTS


def test_response_is_cached_to_disk(cache_dir: Path):
    session = FakeSession([FakeResponse([{"session_key": 1}])])
    client = OpenF1Client(cache_dir=cache_dir, session=session)

    first = client.get("sessions", year=2024)
    second = client.get("sessions", year=2024)

    assert first == second == [{"session_key": 1}]
    assert len(session.calls) == 1  # second call served from cache
    assert list((cache_dir / "sessions").glob("*.json"))


def test_different_params_use_different_cache_entries(cache_dir: Path):
    session = FakeSession([FakeResponse([{"year": 2024}]), FakeResponse([{"year": 2023}])])
    client = OpenF1Client(cache_dir=cache_dir, session=session)

    assert client.get("sessions", year=2024) == [{"year": 2024}]
    assert client.get("sessions", year=2023) == [{"year": 2023}]
    assert len(session.calls) == 2


def test_non_list_payload_is_rejected(cache_dir: Path):
    client = OpenF1Client(cache_dir=cache_dir, session=FakeSession([FakeResponse({"a": 1})]))
    with pytest.raises(OpenF1Error):
        client.get("laps", session_key=1)


def test_http_error_raises(cache_dir: Path):
    client = OpenF1Client(
        cache_dir=cache_dir, session=FakeSession([FakeResponse([], status_code=404)])
    )
    with pytest.raises(OpenF1Error):
        client.get("laps", session_key=1)


def test_empty_response_is_cached_not_refetched(cache_dir: Path):
    session = FakeSession([FakeResponse([])])
    client = OpenF1Client(cache_dir=cache_dir, session=session)
    assert client.get("pit", session_key=1) == []
    assert client.get("pit", session_key=1) == []
    assert len(session.calls) == 1


def test_race_sessions_sorted_and_filtered(cache_dir: Path):
    payload = [
        {"date_start": "2024-06-01T12:00:00+00:00", "location": "Later", "is_cancelled": False},
        {"date_start": "2024-03-01T12:00:00+00:00", "location": "Earlier", "is_cancelled": False},
        {"date_start": "2024-04-01T12:00:00+00:00", "location": "Cancelled", "is_cancelled": True},
    ]
    client = OpenF1Client(cache_dir=cache_dir, session=FakeSession([FakeResponse(payload)]))
    sessions = client.race_sessions(2024)
    assert [s["location"] for s in sessions] == ["Earlier", "Later"]
