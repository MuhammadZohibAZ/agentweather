"""Fusion, imputation, feature engineering and target creation.

The SAME functions run for the backfill (years of data) and the hourly live run (last 8 days),
so training features and live features are computed identically.

Pipeline:  raw (om_*, ow_*, aqicn_*)  ->  fuse()  ->  impute()  ->  engineer()  +  make_targets()
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .aqi import us_aqi

# ------------------------------------------------------------------ 1. fusion (source priority)
# For each fused variable: list of raw columns in priority order. The first non-missing value wins,
# so a lower-priority source automatically fills gaps of a higher-priority source.
WEATHER_PRIORITY = {
    # Open-Meteo first: it is the only source available for BOTH backfill and live -> consistency.
    "temperature": ["om_temperature", "ow_temperature", "aqicn_temperature"],
    "humidity": ["om_humidity", "ow_humidity", "aqicn_humidity"],
    "dew_point": ["om_dew_point"],
    "precipitation": ["om_precipitation", "ow_precipitation"],
    "pressure": ["om_pressure", "ow_pressure"],
    "cloud_cover": ["om_cloud_cover", "ow_cloud_cover"],
    "wind_speed": ["om_wind_speed", "ow_wind_speed"],
    "wind_direction": ["om_wind_direction", "ow_wind_direction"],
    "wind_gusts": ["om_wind_gusts", "ow_wind_gusts"],
    "uv_index": ["om_uv_index"],
}
POLLUTANT_PRIORITY = {
    # OpenWeather first: it has hourly history back to 2020 and is the brief's named source.
    p: [f"ow_{p}", f"om_{p}"] for p in ["pm2_5", "pm10", "o3", "no2", "so2", "co"]
}
BASE_COLUMNS = list(WEATHER_PRIORITY) + list(POLLUTANT_PRIORITY) + ["aqi", "wind_u", "wind_v"]


def _first_available(raw: pd.DataFrame, cols: list[str]) -> pd.Series:
    out = pd.Series(np.nan, index=raw.index)
    for c in cols:
        if c in raw.columns:
            out = out.fillna(pd.to_numeric(raw[c], errors="coerce"))
    return out


def wind_components(speed, direction_deg):
    """Meteorological convention: direction = where the wind comes FROM. Returns (u, v)."""
    rad = np.deg2rad(direction_deg)
    return -speed * np.sin(rad), -speed * np.cos(rad)


def wind_direction_from_uv(u, v):
    return (np.rad2deg(np.arctan2(-u, -v)) + 360) % 360


def hourly_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex to a complete hourly UTC grid so that every missing hour becomes a visible NaN."""
    if df.empty:
        return df
    df = df[~df.index.duplicated(keep="last")].sort_index()
    grid = pd.date_range(df.index.min().floor("h"), df.index.max().floor("h"), freq="h", name="timestamp")
    return df.reindex(grid)


def fuse(raw: pd.DataFrame) -> pd.DataFrame:
    raw = hourly_grid(raw)
    out = pd.DataFrame(index=raw.index)
    for name, cols in {**WEATHER_PRIORITY, **POLLUTANT_PRIORITY}.items():
        out[name] = _first_available(raw, cols)
    # AQI priority: EPA AQI computed from the fused concentrations > AQICN station AQI > Open-Meteo us_aqi
    out["aqi"] = us_aqi(out).fillna(_first_available(raw, ["aqicn_aqi", "om_us_aqi"]))
    # which source supplied the pollutants (useful for the report and for debugging)
    out["pollutant_source_ow"] = raw["ow_pm2_5"].notna().astype(float) if "ow_pm2_5" in raw else 0.0
    return out


# ------------------------------------------------------------------ 2. imputation
CLIP = {"humidity": (0, 100), "cloud_cover": (0, 100), "uv_index": (0, 20), "precipitation": (0, None),
        "wind_speed": (0, None), "wind_gusts": (0, None), "aqi": (0, 500)}


def impute(fused: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Causal (no look-ahead) imputation. Returns (filled frame, mask of 'long-gap' imputations).

    Step 0 (in fuse): fill from the secondary source for the same hour.
    Step 1: forward-fill gaps up to 3 hours (weather persists over short periods).
    Step 2: longer gaps up to 48h: copy the value from the same hour on the previous day
            (daily cycle is the dominant pattern). Precipitation long gaps are set to 0 (dry is
            by far the most common state in Karachi).
    Step 3: anything still missing: column median.
    Only past values are used, so no future information leaks into features.
    Targets are NOT created from step 2/3 values (they would be guesses, not observations).
    """
    df = fused.copy()
    filled = df.ffill(limit=config.FFILL_LIMIT_H)
    long_mask = filled.isna()
    for _ in range(config.SEASONAL_FILL_LIMIT_H // 24):
        filled = filled.fillna(filled.shift(24))
    if "precipitation" in filled:
        filled["precipitation"] = filled["precipitation"].fillna(0.0)
    filled = filled.fillna(filled.median(numeric_only=True))
    for col, (lo, hi) in CLIP.items():
        if col in filled:
            filled[col] = filled[col].clip(lower=lo, upper=hi)
    filled["imputed_count"] = df.isna().sum(axis=1).astype(float)
    return filled, long_mask


def add_derived(filled: pd.DataFrame) -> pd.DataFrame:
    df = filled.copy()
    df["wind_u"], df["wind_v"] = wind_components(df["wind_speed"], df["wind_direction"])
    return df


# ------------------------------------------------------------------ 3. feature engineering
LAGGED = ["aqi", "temperature", "humidity", "precipitation", "uv_index", "wind_speed",
          "wind_u", "wind_v", "pm2_5", "pressure"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Time features + lags + rates of change + rolling stats. Every window ends at t (no leakage)."""
    out = df.copy()
    idx = out.index
    local = idx.tz_localize("UTC").tz_convert(config.LOCAL_TZ)
    out["hour"] = local.hour.astype(float)
    out["day_of_week"] = local.dayofweek.astype(float)
    out["month"] = local.month.astype(float)
    out["day_of_year"] = local.dayofyear.astype(float)
    out["is_weekend"] = (local.dayofweek >= 5).astype(float)
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * out["hour"] / 24), np.cos(2 * np.pi * out["hour"] / 24)
    out["doy_sin"], out["doy_cos"] = np.sin(2 * np.pi * out["day_of_year"] / 365.25), np.cos(2 * np.pi * out["day_of_year"] / 365.25)

    new = {}
    for c in LAGGED:
        s = out[c]
        new[f"{c}_lag1"] = s.shift(1)
        new[f"{c}_lag3"] = s.shift(3)
        new[f"{c}_lag24"] = s.shift(24)
        new[f"{c}_diff1"] = s.diff(1)          # rate of change per hour
        new[f"{c}_diff3"] = s.diff(3)
        new[f"{c}_roll6_mean"] = s.rolling(6, min_periods=6).mean()
        new[f"{c}_roll24_mean"] = s.rolling(24, min_periods=24).mean()
        new[f"{c}_roll24_std"] = s.rolling(24, min_periods=24).std()
    new["precipitation_roll24_sum"] = out["precipitation"].rolling(24, min_periods=24).sum()
    new["temperature_roll24_max"] = out["temperature"].rolling(24, min_periods=24).max()
    return pd.concat([out, pd.DataFrame(new, index=idx)], axis=1)


NON_FEATURES = {"city", "ts", "timestamp", "wind_direction", "imputed_count", "pollutant_source_ow"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURES and not c.startswith("target_")]


# ------------------------------------------------------------------ 4. targets
def make_targets(df: pd.DataFrame, long_mask: pd.DataFrame) -> pd.DataFrame:
    """Row t holds the observed value at t+24h. The newest 24 rows have no target yet (NaN)."""
    h = config.HORIZON_H
    t = pd.DataFrame(index=df.index)
    for c in config.REGRESSION_TARGETS:
        base = df[c].copy()
        if c in ("wind_u", "wind_v"):
            base[long_mask["wind_speed"] | long_mask["wind_direction"]] = np.nan
        elif c in long_mask:
            base[long_mask[c]] = np.nan
        t[f"target_{c}"] = base.shift(-h)
    rain = (df["precipitation"] >= config.RAIN_THRESHOLD_MM).astype(float)
    rain[long_mask["precipitation"]] = np.nan
    t["target_rain"] = rain.shift(-h)
    return t


# ------------------------------------------------------------------ full pipeline
def build(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """raw -> (features, targets), both with city/ts/timestamp columns, rows with full history only."""
    fused = fuse(raw)
    filled, long_mask = impute(fused)
    full = engineer(add_derived(filled))
    targets = make_targets(full, long_mask)
    # first 24 rows lack lag/rolling history
    full = full.iloc[24:]
    targets = targets.loc[full.index]
    return _with_keys(full), _with_keys(targets)


def _with_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.insert(0, "timestamp", df.index)
    df.insert(0, "ts", ((df.index - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).astype("int64"))
    df.insert(0, "city", config.CITY)
    return df.reset_index(drop=True)


def raw_with_keys(raw: pd.DataFrame) -> pd.DataFrame:
    raw = hourly_grid(raw)
    return _with_keys(raw)
