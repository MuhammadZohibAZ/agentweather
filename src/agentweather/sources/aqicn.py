"""AQICN / WAQI (free token): live US-EPA AQI from ground stations. No free history API.

Guard rails (found while testing on 2026-11-30): Karachi's only AQICN station (US Consulate) has not
reported since March 2025, the city feed returns that 20-month-old value, and the nearest-station
lookup returns Ahmedabad (~700 km away). A reading is therefore accepted only if the station is
within AQICN_MAX_DISTANCE_KM and the reading is at most AQICN_MAX_AGE_H old; otherwise the source
is reported as unavailable (logged as a source error) and nothing is stored.
"""
from __future__ import annotations

import math

import pandas as pd

from .. import config
from . import get_json


def available() -> bool:
    return bool(config.AQICN_API_TOKEN)


def fetch_current() -> pd.DataFrame:
    if not available():
        return pd.DataFrame()
    payload = get_json(f"https://api.waqi.info/feed/geo:{config.LAT};{config.LON}/",
                       {"token": config.AQICN_API_TOKEN})
    if payload.get("status") != "ok":
        raise RuntimeError(f"AQICN error: {payload.get('data')}")
    d = payload["data"]
    iaqi = d.get("iaqi", {})
    station = str((d.get("city") or {}).get("name", ""))
    geo = (d.get("city") or {}).get("geo") or [None, None]
    if None not in geo:
        km = _distance_km(config.LAT, config.LON, float(geo[0]), float(geo[1]))
        if km > config.AQICN_MAX_DISTANCE_KM:
            raise RuntimeError(f"nearest station '{station}' is {km:.0f} km away (limit {config.AQICN_MAX_DISTANCE_KM} km)")

    def v(key):
        return (iaqi.get(key) or {}).get("v")

    ts = pd.Timestamp(d["time"]["iso"]).tz_convert("UTC").tz_localize(None).floor("h")
    age_h = (pd.Timestamp.utcnow().tz_localize(None) - ts) / pd.Timedelta("1h")
    if age_h > config.AQICN_MAX_AGE_H:
        raise RuntimeError(f"station '{station}' reading is {age_h:.0f} h old (limit {config.AQICN_MAX_AGE_H} h)")
    aqi = d.get("aqi")
    row = {
        "aqicn_aqi": float(aqi) if isinstance(aqi, (int, float)) else None,  # "-" when station is down
        "aqicn_pm25_subindex": v("pm25"),
        "aqicn_pm10_subindex": v("pm10"),
        "aqicn_temperature": v("t"),
        "aqicn_humidity": v("h"),
        "aqicn_station": station,
    }
    return pd.DataFrame([row], index=pd.DatetimeIndex([ts], name="timestamp"))


def _distance_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(a))
