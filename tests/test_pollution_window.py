"""OpenWeather history stopped answering for hours older than ~3 days (live, 2026-12-18)."""
import pandas as pd
import pytest

from agentweather import config
from agentweather.sources import openweather

END = pd.Timestamp("2026-12-21 14:00")


def _api(oldest_ok):
    def get_json(url, params, **kw):
        if params["start"] < oldest_ok.timestamp():
            raise RuntimeError("504")
        return {"list": [{"dt": t, "main": {"aqi": 3}, "components": {"pm2_5": 50.0}}
                         for t in range(params["start"], params["end"] + 1, 3600)]}
    return get_json


def test_all_days_joined_without_duplicates(monkeypatch):
    monkeypatch.setattr(config, "OPENWEATHER_API_KEY", "x")
    monkeypatch.setattr(openweather, "get_json", _api(END - pd.Timedelta(days=9)))
    df = openweather.fetch_pollution_recent(END.to_pydatetime(), 3)
    assert len(df) == 73 and df.index.is_unique and df.index.max() == END


def test_newest_days_survive_when_older_ones_fail(monkeypatch):
    monkeypatch.setattr(config, "OPENWEATHER_API_KEY", "x")
    monkeypatch.setattr(openweather, "get_json", _api(END - pd.Timedelta(days=2)))
    df = openweather.fetch_pollution_recent(END.to_pydatetime(), 3)
    assert len(df) == 49 and df.index.max() == END


def test_full_outage_is_reported(monkeypatch):
    monkeypatch.setattr(config, "OPENWEATHER_API_KEY", "x")
    monkeypatch.setattr(openweather, "get_json", _api(END + pd.Timedelta(days=1)))
    with pytest.raises(RuntimeError):
        openweather.fetch_pollution_recent(END.to_pydatetime(), 3)
