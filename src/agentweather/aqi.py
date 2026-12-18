"""US EPA AQI from pollutant concentrations.

OpenWeather reports AQI on its own 1-5 scale and AQICN on the US EPA 0-500 scale, so the two can
NOT be averaged. We instead compute the EPA AQI ourselves from the raw concentrations (ug/m3),
so the AQI target is on the same 0-500 scale as AQICN and the alert thresholds.

Simplification (documented in the report): we apply the breakpoints to hourly concentrations
instead of the official 24h (PM) / 8h (O3, CO) averages, i.e. an "hourly AQI" like AQICN shows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# (C_low, C_high, I_low, I_high). PM2.5 uses the 2024 revised EPA breakpoints.
BREAKPOINTS = {
    "pm2_5": [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150), (55.5, 125.4, 151, 200),
              (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)],
    "pm10": [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150), (255, 354, 151, 200),
             (355, 424, 201, 300), (425, 604, 301, 500)],
    "o3": [(0, 54, 0, 50), (55, 70, 51, 100), (71, 85, 101, 150), (86, 105, 151, 200), (106, 200, 201, 300)],  # ppb
    "no2": [(0, 53, 0, 50), (54, 100, 51, 100), (101, 360, 101, 150), (361, 649, 151, 200),
            (650, 1249, 201, 300), (1250, 2049, 301, 500)],  # ppb
    "so2": [(0, 35, 0, 50), (36, 75, 51, 100), (76, 185, 101, 150), (186, 304, 151, 200),
            (305, 604, 201, 300), (605, 1004, 301, 500)],  # ppb
    "co": [(0.0, 4.4, 0, 50), (4.5, 9.4, 51, 100), (9.5, 12.4, 101, 150), (12.5, 15.4, 151, 200),
           (15.5, 30.4, 201, 300), (30.5, 50.4, 301, 500)],  # ppm
}
# ug/m3 -> ppb (ppm for CO) at 25 C, 1 atm
TO_UNIT = {"pm2_5": 1.0, "pm10": 1.0, "o3": 1 / 1.96, "no2": 1 / 1.88, "so2": 1 / 2.62, "co": 1 / 1145.0}
TRUNCATE = {"pm2_5": 1, "pm10": 0, "o3": 0, "no2": 0, "so2": 0, "co": 1}


def sub_index(pollutant: str, conc: np.ndarray) -> np.ndarray:
    c = np.asarray(conc, dtype=float) * TO_UNIT[pollutant]
    digits = TRUNCATE[pollutant]
    c = np.floor(c * 10 ** digits) / 10 ** digits  # EPA truncation rule
    out = np.full(c.shape, np.nan)
    bps = BREAKPOINTS[pollutant]
    for lo, hi, ilo, ihi in bps:
        upper = hi + (0.1 if digits else 1)  # include values between hi and next lo
        m = (c >= lo) & (c < upper)
        out[m] = (ihi - ilo) / (hi - lo) * (np.minimum(c[m], hi) - lo) + ilo
    _, top_hi, _, top_index = bps[-1]
    out[c >= top_hi] = float(top_index)  # beyond the table: cap at the highest index
    return out


def us_aqi(df: pd.DataFrame) -> pd.Series:
    """Overall AQI = max sub-index over available pollutants. Columns: pm2_5, pm10, o3, no2, so2, co."""
    subs = [sub_index(p, df[p].values) for p in BREAKPOINTS if p in df.columns]
    if not subs:
        return pd.Series(np.nan, index=df.index)
    stacked = np.vstack(subs)
    with np.errstate(all="ignore"):
        best = np.where(np.isnan(stacked).all(axis=0), np.nan, np.nanmax(np.where(np.isnan(stacked), -1, stacked), axis=0))
    return pd.Series(best, index=df.index).round(0)
