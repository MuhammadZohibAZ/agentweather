import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    """Every test gets its own empty mirror store and no API keys (fully offline)."""
    from agentweather import config, store

    monkeypatch.setattr(config, "LOCAL_STORE_DIR", tmp_path / "store")
    monkeypatch.setattr(config, "HOPSWORKS_API_KEY", "")
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(store.LocalStore.__init__, "__defaults__", (tmp_path / "store",))
    monkeypatch.setattr(store, "_STORE", None)
    config.use_city(config.PRIMARY_CITY)
    from agentweather.agents import forecast_agent
    forecast_agent._BUNDLE_CACHE.clear()
    yield
    config.use_city(config.PRIMARY_CITY)


def synthetic_raw(hours: int = 24 * 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-06-01", periods=hours, freq="h", name="timestamp")
    h = idx.hour.values
    day = np.sin(2 * np.pi * (h - 9) / 24)
    df = pd.DataFrame(index=idx)
    df["om_temperature"] = 30 + 5 * day + rng.normal(0, 0.5, hours)
    df["om_humidity"] = 70 - 15 * day + rng.normal(0, 2, hours)
    df["om_dew_point"] = 22 + rng.normal(0, 0.5, hours)
    df["om_precipitation"] = np.where(rng.random(hours) < 0.05, rng.exponential(2, hours), 0.0)
    df["om_pressure"] = 1005 + rng.normal(0, 1, hours)
    df["om_cloud_cover"] = rng.uniform(0, 100, hours)
    df["om_wind_speed"] = 15 + 5 * day + rng.normal(0, 1, hours)
    df["om_wind_direction"] = 225 + rng.normal(0, 20, hours)
    df["om_wind_gusts"] = df["om_wind_speed"] * 1.5
    df["om_uv_index"] = np.clip(10 * np.sin(np.pi * (h - 6) / 12), 0, None) * ((h >= 6) & (h <= 18))
    for p, base in [("pm2_5", 30), ("pm10", 80), ("o3", 60), ("no2", 20), ("so2", 10), ("co", 400)]:
        df[f"om_{p}"] = base * (1 + 0.3 * rng.standard_normal(hours)).clip(0.1)
    df["om_us_aqi"] = 90.0
    return df
