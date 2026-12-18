"""API keys must never reach the public mirror or an error message."""
import pandas as pd
import pytest
import requests

from agentweather import config, sources
from agentweather.store import get_store

KEY = "abcd1234secretkey"


def test_http_error_does_not_contain_key(monkeypatch):
    monkeypatch.setattr(config, "OPENWEATHER_API_KEY", KEY)
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)

    def boom(url, params, timeout):
        raise requests.HTTPError(f"401 Client Error for url: {url}?lat=1&appid={params['appid']}")

    monkeypatch.setattr(sources.requests, "get", boom)
    with pytest.raises(RuntimeError) as e:
        sources.get_json("https://x.test", {"appid": KEY})
    assert KEY not in str(e.value) and "appid=***" in str(e.value)


def test_store_redacts_text_columns(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", KEY)
    store = get_store()
    store.write("agent_failure_log", pd.DataFrame({
        "call_id": ["1"], "created_at": [pd.Timestamp("2026-12-18")], "agent": ["a"],
        "error": [f"bad key {KEY} in organization org_01abcdefghijkl"]}))
    assert store.read("agent_failure_log").error.iloc[0] == "bad key *** in organization org_***"
