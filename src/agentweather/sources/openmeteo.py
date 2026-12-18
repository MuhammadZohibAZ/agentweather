"""Open-Meteo (free, no key): weather + UV (historical-forecast / forecast APIs) and air quality.

Why Open-Meteo for weather: OpenWeather's free tier has no historical weather, so the backfill
needs another source. The *same* Open-Meteo model data is available both historically and live,
which keeps training data and live data consistent (train/serve consistency).
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from .. import config
from . import get_json

WEATHER_VARS = {
    "temperature_2m": "om_temperature",
    "relative_humidity_2m": "om_humidity",
    "dew_point_2m": "om_dew_point",
    "precipitation": "om_precipitation",
    "pressure_msl": "om_pressure",
    "cloud_cover": "om_cloud_cover",
    "wind_speed_10m": "om_wind_speed",        # km/h
    "wind_direction_10m": "om_wind_direction",  # degrees, direction the wind comes FROM
    "wind_gusts_10m": "om_wind_gusts",
    "uv_index": "om_uv_index",
}
AIR_VARS = {
    "pm2_5": "om_pm2_5",
    "pm10": "om_pm10",
    "ozone": "om_o3",
    "nitrogen_dioxide": "om_no2",
    "sulphur_dioxide": "om_so2",
    "carbon_monoxide": "om_co",
    "us_aqi": "om_us_aqi",
}

HIST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
LIVE_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def _to_frame(payload: dict, mapping: dict) -> pd.DataFrame:
    hourly = payload.get("hourly", {})
    if not hourly or "time" not in hourly:
        return pd.DataFrame()
    df = pd.DataFrame({new: hourly.get(old) for old, new in mapping.items()})
    df.index = pd.to_datetime(hourly["time"])  # requested in GMT -> naive UTC
    df.index.name = "timestamp"
    return df.astype(float)


def _chunks(start: date, end: date, days: int):
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=days - 1), end)
        yield cur, nxt
        cur = nxt + timedelta(days=1)


def fetch_history(start: date, end: date) -> pd.DataFrame:
    """Weather + air quality for [start, end] (inclusive dates, UTC)."""
    base = {"latitude": config.LAT, "longitude": config.LON, "timezone": "GMT"}
    weather, air = [], []
    slow = {"timeout": 120, "retries": 5}  # 4-month history chunks regularly need more than 30 s
    for a, b in _chunks(start, end, 120):
        p = {**base, "start_date": a.isoformat(), "end_date": b.isoformat()}
        weather.append(_to_frame(get_json(HIST_URL, {**p, "hourly": ",".join(WEATHER_VARS)}, **slow), WEATHER_VARS))
        air.append(_to_frame(get_json(AIR_URL, {**p, "hourly": ",".join(AIR_VARS)}, **slow), AIR_VARS))
    w = pd.concat(weather) if weather else pd.DataFrame()
    q = pd.concat(air) if air else pd.DataFrame()
    return w.join(q, how="outer")


def fetch_recent(past_days: int) -> pd.DataFrame:
    """Live run: the last `past_days` days up to now (same variables)."""
    base = {"latitude": config.LAT, "longitude": config.LON, "timezone": "GMT",
            "past_days": past_days, "forecast_days": 1}
    w = _to_frame(get_json(LIVE_URL, {**base, "hourly": ",".join(WEATHER_VARS)}), WEATHER_VARS)
    q = _to_frame(get_json(AIR_URL, {**base, "hourly": ",".join(AIR_VARS)}), AIR_VARS)
    return w.join(q, how="outer")
