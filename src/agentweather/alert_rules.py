"""Fixed hazard rules for all six metrics (no LLM involved in deciding IF there is a hazard).

Thresholds follow public standards where they exist:
  AQI       US EPA categories
  UV        WHO / EPA UV index categories
  Heat      NOAA heat index categories (temperature + humidity)
  Rain      WMO/PMD-style hourly intensity (moderate >= 2.5 mm/h, heavy >= 7.6 mm/h) and a
            24h total that causes urban flooding in Karachi (>= 50 mm)
  Wind      Beaufort scale (fresh/strong breeze for dust, gale)
The LLM is only used afterwards to WORD the alerts for each audience.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = {1: "advisory", 2: "warning", 3: "danger", 4: "hazardous"}

# metric -> list of (threshold, level, label); evaluated on the 24h forecast peak (or low for "<=")
RULES = {
    "aqi": [(101, 1, "Unhealthy for sensitive groups"), (151, 2, "Unhealthy"), (201, 3, "Very unhealthy"),
            (301, 4, "Hazardous air")],
    "temperature": [(38, 1, "Very hot"), (40, 2, "Extreme heat"), (45, 3, "Dangerous heat")],
    "heat_index": [(32, 1, "Heat stress: extreme caution"), (41, 2, "Heat stress: danger"),
                   (54, 3, "Heat stress: extreme danger")],
    "precipitation": [(2.5, 1, "Moderate rain"), (7.6, 2, "Heavy rain")],
    "precipitation_24h": [(20, 1, "Significant rainfall"), (50, 3, "Urban flooding risk")],
    "rain": [(0.6, 1, "Rain likely")],
    "uv_index": [(6, 1, "High UV"), (8, 2, "Very high UV"), (11, 3, "Extreme UV")],
    "wind_speed": [(30, 1, "Breezy, blowing dust"), (50, 2, "Strong winds"), (75, 3, "Gale-force winds")],
    "humidity": [(90, 1, "Very humid, muggy")],
}
LOW_RULES = {
    "temperature": [(8, 1, "Cold night")],
    "humidity": [(20, 1, "Very dry air")],
}


def heat_index_c(t_c, rh):
    """NOAA Rothfusz regression (valid when T >= 27 C); otherwise returns the temperature."""
    t = np.asarray(t_c) * 9 / 5 + 32
    rh = np.asarray(rh)
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh - 6.83783e-3 * t ** 2
          - 5.481717e-2 * rh ** 2 + 1.22874e-3 * t ** 2 * rh + 8.5282e-4 * t * rh ** 2 - 1.99e-6 * t ** 2 * rh ** 2)
    hi_c = (hi - 32) * 5 / 9
    return np.where(np.asarray(t_c) >= 27, hi_c, np.asarray(t_c))


def evaluate(fc: pd.DataFrame) -> list[dict]:
    """fc: index = target_time (next 24h), columns = metrics. Returns hazards sorted by level (desc)."""
    series = {c: fc[c] for c in fc.columns}
    series["heat_index"] = pd.Series(heat_index_c(fc["temperature"], fc["humidity"]), index=fc.index)
    series["precipitation_24h"] = pd.Series(fc["precipitation"].sum(), index=fc.index[-1:])
    hazards = []
    for metric, rules in RULES.items():
        s = series.get(metric)
        if s is None or s.dropna().empty:
            continue
        peak_time, peak = s.idxmax(), float(s.max())
        hit = [r for r in rules if peak >= r[0]]
        if hit:
            thr, level, label = hit[-1]
            hazards.append(_hazard(metric, level, label, peak, peak_time, thr, ">=", s))
    for metric, rules in LOW_RULES.items():
        s = series.get(metric)
        if s is None or s.dropna().empty:
            continue
        low_time, low = s.idxmin(), float(s.min())
        hit = [r for r in rules if low <= r[0]]
        if hit:
            thr, level, label = hit[0]
            hazards.append(_hazard(metric, level, label, low, low_time, thr, "<=", s))
    return sorted(hazards, key=lambda h: -h["level"])


def _hazard(metric, level, label, value, when, thr, op, s):
    above = s[s >= thr] if op == ">=" else s[s <= thr]
    return {"metric": metric, "level": int(level), "severity": LEVELS[level], "label": label,
            "peak_value": round(value, 0 if metric == "aqi" else 2 if metric == "rain" else 1), "peak_time": pd.Timestamp(when), "threshold": thr, "operator": op,
            "hours_affected": int(len(above)), "key": f"{metric}:{LEVELS[level]}"}


# --------------------------------------------------------------------------- template wording
ADVICE = {
    "aqi": ("Air quality will be poor; limit long outdoor activity.",
            "People with asthma, heart or lung disease, children and the elderly should stay indoors and keep medication at hand.",
            "Wear an N95 mask, take regular indoor breaks and avoid heavy exertion outdoors."),
    "temperature": ("Expect very high temperatures; drink plenty of water and stay in the shade.",
                    "Elderly people, infants and people with chronic illness should stay in cool rooms.",
                    "Shift heavy work to early morning, drink water every 20 minutes and rest in the shade."),
    "heat_index": ("Heat and humidity together make it feel much hotter than the thermometer shows.",
                   "Heat stroke risk is high for the elderly, children and the sick; stay in cool places.",
                   "Follow a work-rest schedule, wear light clothing and watch co-workers for heat illness."),
    "precipitation": ("Rain may cause waterlogging and traffic disruption; avoid underpasses.",
                      "Avoid travel through flooded roads; keep emergency supplies ready.",
                      "Stay away from electrical lines and open drains; pause work at height."),
    "precipitation_24h": ("Heavy rainfall totals may cause urban flooding; avoid low-lying areas.",
                          "Prepare to stay indoors; keep medicines and power backups ready.",
                          "Suspend outdoor and roadside work during heavy downpours."),
    "rain": ("Rain is likely; carry an umbrella and drive carefully.",
             "Take care on slippery roads and stairs.",
             "Plan for wet conditions and secure loose materials."),
    "uv_index": ("UV radiation will be strong around midday; use sunscreen and a hat.",
                 "Fair-skinned people, children and those on photosensitive medication should avoid midday sun.",
                 "Cover skin, wear sunglasses and a hat, and take shaded breaks between 11:00 and 15:00."),
    "wind_speed": ("Strong winds may blow dust and loose objects; secure items on rooftops.",
                   "Dust can trigger asthma; keep windows closed and use a mask outdoors.",
                   "Avoid work at height and on scaffolding; wear eye protection against dust."),
    "humidity": ("Unusual humidity levels expected; stay hydrated and keep living spaces ventilated.",
                 "People with respiratory conditions may feel discomfort; limit exertion.",
                 "Take extra breaks and drink fluids regularly."),
}
AUDIENCES = ["general_public", "sensitive_groups", "outdoor_workers"]


def header(h: dict, local_time: str) -> str:
    """Deterministic part of every alert: the numbers always come from code, never from the LLM."""
    return (f"{h['severity'].upper()}: {h['label']} ({h['metric'].replace('_', ' ')} {h['operator']} "
            f"{h['threshold']}, peak {h['peak_value']} around {local_time}).")


def template_advice(h: dict) -> dict:
    return dict(zip(AUDIENCES, ADVICE.get(h["metric"], ADVICE["humidity"])))
