"""OpenWeather (free key): air-pollution history + current air pollution + current weather.

The free tier gives hourly pollutant concentrations back to Nov 2020 (air_pollution/history),
which is the primary source of the pollutant features and of the AQI target.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from .. import config
from . import get_json

BASE = "https://api.openweathermap.org/data/2.5"
COMPONENTS = {"pm2_5": "ow_pm2_5", "pm10": "ow_pm10", "o3": "ow_o3", "no2": "ow_no2", "so2": "ow_so2", "co": "ow_co"}


def available() -> bool:
    return bool(config.OPENWEATHER_API_KEY)


def _pollution_frame(items: list) -> pd.DataFrame:
    rows = []
    for it in items:
        row = {new: it.get("components", {}).get(old) for old, new in COMPONENTS.items()}
        row["ow_aqi_index_1_5"] = it.get("main", {}).get("aqi")  # OpenWeather's own 1-5 scale (NOT US AQI)
        row["timestamp"] = pd.to_datetime(it["dt"], unit="s")
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index("timestamp").astype(float)
    df.index = df.index.floor("h")
    return df[~df.index.duplicated(keep="last")]


def fetch_pollution_history(start: datetime, end: datetime) -> pd.DataFrame:
    if not available():
        return pd.DataFrame()
    frames = []
    step = 30 * 24 * 3600
    s, e = int(pd.Timestamp(start).timestamp()), int(pd.Timestamp(end).timestamp())
    for a in range(s, e + 1, step):
        b = min(a + step - 1, e)
        payload = get_json(f"{BASE}/air_pollution/history",
                           {"lat": config.LAT, "lon": config.LON, "start": a, "end": b,
                            "appid": config.OPENWEATHER_API_KEY})
        frames.append(_pollution_frame(payload.get("list", [])))
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames).sort_index() if frames else pd.DataFrame()


def fetch_pollution_recent(end: datetime, days: int) -> pd.DataFrame:
    """Live run: the last `days` days in one-day requests, newest first, keeping whatever arrives.

    Since 2026-12-18 the history endpoint answers 502/504 for anything older than about 3 days, and one
    long request then loses the fresh hours too. Older hours are already in the store.
    """
    if not available():
        return pd.DataFrame()
    frames, day = [], 24 * 3600
    e = int(pd.Timestamp(end).timestamp())
    for i in range(days):
        try:
            payload = get_json(f"{BASE}/air_pollution/history",
                               {"lat": config.LAT, "lon": config.LON, "start": e - (i + 1) * day, "end": e - i * day,
                                "appid": config.OPENWEATHER_API_KEY}, retries=2, timeout=15)
        except RuntimeError as exc:
            if not frames:
                raise
            print(f"[fetch] openweather pollution: kept the newest {i} of {days} days ({exc})")
            break  # older days would fail too
        frames.append(_pollution_frame(payload.get("list", [])))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated(keep="last")]


def fetch_current_weather() -> pd.DataFrame:
    """One row for the current hour. Used as fallback for Open-Meteo and stored raw for comparison."""
    if not available():
        return pd.DataFrame()
    p = get_json(f"{BASE}/weather", {"lat": config.LAT, "lon": config.LON, "units": "metric",
                                     "appid": config.OPENWEATHER_API_KEY})
    ts = pd.to_datetime(p["dt"], unit="s").floor("h")
    wind = p.get("wind", {})
    row = {
        "ow_temperature": p.get("main", {}).get("temp"),
        "ow_humidity": p.get("main", {}).get("humidity"),
        "ow_pressure": p.get("main", {}).get("pressure"),
        "ow_cloud_cover": p.get("clouds", {}).get("all"),
        "ow_wind_speed": None if wind.get("speed") is None else wind["speed"] * 3.6,  # m/s -> km/h
        "ow_wind_direction": wind.get("deg"),
        "ow_wind_gusts": None if wind.get("gust") is None else wind["gust"] * 3.6,
        "ow_precipitation": (p.get("rain") or {}).get("1h", 0.0),
    }
    return pd.DataFrame([row], index=pd.DatetimeIndex([ts], name="timestamp")).astype(float)
