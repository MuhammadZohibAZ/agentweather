"""Weather Report Agent: one news-style report from the forecasts and alerts.

Runs (decided by `should_report`) once a day at 06:00 local time, whenever there is no report in
the last 24 hours, and after any NEW alert. Falls back to a deterministic template.
"""
from __future__ import annotations

import json
import uuid

import numpy as np
import pandas as pd

from .. import config
from ..llm import call_json, fallback_record
from ..store import get_store, utcnow

SYSTEM = ("You are a newspaper weather correspondent in {city}. Write an engaging but factual news-style "
          "weather report for the next 24 hours: a headline (max 12 words) and a body of 120-200 words "
          "with short paragraphs. Use ONLY the numbers given, mention every alert and its audience advice, and "
          "use local time. Answer ONLY with JSON: {{\"headline\": str, \"body\": str}}")

COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def compass(deg: float) -> str:
    return COMPASS[int(((deg % 360) + 22.5) // 45) % 8]


def should_report(state: dict) -> str:
    now = pd.Timestamp(state["now"])
    last = (state.get("prev") or {}).get("last_report_at")
    if state.get("new_alert_keys"):
        return "new_alert"
    if not last or now - pd.Timestamp(last) >= pd.Timedelta(hours=24):
        return "no_report_in_24h"
    if now.tz_localize("UTC").tz_convert(config.LOCAL_TZ).hour == config.REPORT_HOUR_LOCAL:
        return "daily_schedule"
    return "skip"


def summarise(fc: pd.DataFrame) -> dict:
    loc = fc.index.tz_localize("UTC").tz_convert(config.LOCAL_TZ)

    def at(series, fn):
        i = int(getattr(np, fn)(series.values))
        return round(float(series.iloc[i]), 1), loc[i].strftime("%a %H:%M")

    return {
        "period_local": f"{loc[0]:%a %d %b %H:%M} to {loc[-1]:%a %d %b %H:%M}",
        "temperature_c": {"min": at(fc.temperature, "argmin"), "max": at(fc.temperature, "argmax")},
        "aqi": {"min": at(fc.aqi, "argmin"), "max": at(fc.aqi, "argmax")},
        "humidity_pct": {"min": at(fc.humidity, "argmin"), "max": at(fc.humidity, "argmax")},
        "uv_index_max": at(fc.uv_index, "argmax"),
        "rain_total_mm": round(float(fc.precipitation.sum()), 1),
        "rain_probability_max": round(float(fc.rain.max()), 2),
        "wind_kmh_max": at(fc.wind_speed, "argmax"),
        "wind_from_mostly": compass(float(np.rad2deg(np.arctan2(-fc.wind_u.mean(), -fc.wind_v.mean())) % 360)),
    }


def template_report(s: dict, hazards: list[dict]) -> dict:
    t, a = s["temperature_c"], s["aqi"]
    head = f"{config.CITY}: {t['max'][0]:.0f}C high, AQI peaking at {a['max'][0]:.0f}"
    body = [f"{config.CITY} can expect temperatures between {t['min'][0]}C ({t['min'][1]}) and {t['max'][0]}C "
            f"({t['max'][1]}) over the next 24 hours ({s['period_local']}).",
            f"Air quality will range from AQI {a['min'][0]:.0f} to {a['max'][0]:.0f}, with the worst air around {a['max'][1]}. "
            f"Humidity will swing between {s['humidity_pct']['min'][0]:.0f}% and {s['humidity_pct']['max'][0]:.0f}%.",
            f"UV will peak at {s['uv_index_max'][0]} around {s['uv_index_max'][1]}. Winds mostly from the "
            f"{s['wind_from_mostly']}, up to {s['wind_kmh_max'][0]:.0f} km/h. Expected rainfall: {s['rain_total_mm']} mm "
            f"(highest hourly rain chance {s['rain_probability_max']:.0%})."]
    if hazards:
        body.append("Active alerts: " + "; ".join(f"{h['severity']} - {h['label']} (peak {h['peak_value']})" for h in hazards)
                    + ". Sensitive groups and outdoor workers should follow the advice in the alert panel.")
    else:
        body.append("No weather or air-quality hazards are expected.")
    return {"headline": head, "body": "\n\n".join(body)}


def report_node(state: dict) -> dict:
    reason = should_report(state)
    if reason == "skip":
        print("[report] skipped (report from the last 24h is still current)")
        return {"report_reason": reason}
    fc = state["forecasts"]
    s = summarise(fc)
    hazards = [{k: (str(v) if k == "peak_time" else v) for k, v in h.items()} for h in state.get("hazards", [])]
    prompt = f"Forecast summary:\n{json.dumps(s, indent=1)}\n\nAlerts:\n{json.dumps(hazards, indent=1, default=str)}"

    def valid(d):
        return isinstance(d.get("headline"), str) and isinstance(d.get("body"), str) and len(d["body"]) > 200

    data, calls = call_json("weather_report_agent", SYSTEM.format(city=config.CITY), prompt, valid)
    generated_by = "llm" if data else "template"
    if not data:
        data = template_report(s, state.get("hazards", []))
        calls.append(fallback_record("weather_report_agent", prompt, json.dumps(data)))
    report = {"report_id": uuid.uuid4().hex, "created_at": utcnow(), "run_id": state["run_id"],
              "headline": data["headline"].strip(), "body": data["body"].strip(), "trigger": reason,
              "generated_by": generated_by, "alert_count": len(state.get("hazards", [])),
              "summary_json": json.dumps(s, default=str)}
    get_store().write("weather_reports", pd.DataFrame([report]))
    print(f"[report] ({reason}, {generated_by}) {report['headline']}")
    return {"report": report, "report_reason": reason, "llm_calls": calls}
