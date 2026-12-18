"""Alert Agent: fixed rules decide the hazards; the LLM only words the advice for three audiences.

Message = deterministic header with the numbers (from code) + advice text (LLM, or template).
To stay far inside the free Groq quota, LLM advice is cached and only regenerated when the set of
hazards changes or the cached text is older than ALERT_LLM_REFRESH_H. If the LLM fails or returns
something unusable, the template advice is used (fallback).
"""
from __future__ import annotations

import json
import uuid

import pandas as pd

from .. import config
from ..alert_rules import AUDIENCES, evaluate, header, template_advice
from ..llm import _record, call_json, fallback_record
from ..store import get_store, utcnow

ALERT_LLM_REFRESH_H = 6
SYSTEM = ("You are a public-safety weather communicator for {city}. For each hazard write short, calm, "
          "actionable advice (max 40 words) for three audiences. Do NOT repeat numbers, times or severity: "
          "a header with those facts is added automatically. Answer ONLY with JSON: "
          "{{\"alerts\": [{{\"key\": str, \"general_public\": str, \"sensitive_groups\": str, "
          "\"outdoor_workers\": str}}]}}")


def _local(ts) -> str:
    return pd.Timestamp(ts).tz_localize("UTC").tz_convert(config.LOCAL_TZ).strftime("%a %H:%M")


def _advice_from_llm(hazards: list[dict], prev: dict, now: pd.Timestamp) -> tuple[dict, str, list[dict]]:
    """Returns ({key: {audience: advice}}, generated_by, call records)."""
    keys = sorted(h["key"] for h in hazards)
    cache = prev.get("alert_advice") or {}
    cached_at = prev.get("alert_advice_at")
    fresh = cached_at and now - pd.Timestamp(cached_at) < pd.Timedelta(hours=ALERT_LLM_REFRESH_H)
    if fresh and sorted(cache) == keys and prev.get("alert_advice_by") == "llm":
        rec = _record("alert_agent", "cache", "reuse advice for " + ",".join(keys), json.dumps(cache), 0, "cached")
        return cache, "llm_cached", [rec]

    facts = [{"key": h["key"], "metric": h["metric"], "severity": h["severity"], "label": h["label"],
              "hours_affected": h["hours_affected"]} for h in hazards]
    prompt = f"Hazards for the next 24 hours in {config.CITY}:\n{json.dumps(facts, indent=1)}"

    def valid(d):
        items = d.get("alerts")
        return (isinstance(items, list) and {i.get("key") for i in items if isinstance(i, dict)} >= set(keys) and
                all(isinstance(i.get(a), str) and len(i[a]) > 10 for i in items for a in AUDIENCES))

    data, calls = call_json("alert_agent", SYSTEM.format(city=config.CITY), prompt, valid)
    if data:
        return {i["key"]: {a: i[a] for a in AUDIENCES} for i in data["alerts"] if i.get("key") in keys}, "llm", calls
    calls.append(fallback_record("alert_agent", prompt, "template advice used"))
    return {h["key"]: template_advice(h) for h in hazards}, "template", calls


def alert_node(state: dict) -> dict:
    fc = state["forecasts"]
    now = pd.Timestamp(state["now"])
    prev = state.get("prev") or {}
    hazards = evaluate(fc[[c for c in fc.columns if c != "origin_time"]])
    prev_keys = set(prev.get("alert_keys", []))
    new_keys = [h["key"] for h in hazards if h["key"] not in prev_keys]
    calls, alerts, advice, generated_by = [], [], {}, ""
    if hazards:
        advice, generated_by, calls = _advice_from_llm(hazards, prev, now)
        created = utcnow()
        for h in hazards:
            adv = advice.get(h["key"]) or template_advice(h)
            head = header(h, _local(h["peak_time"]))
            for aud in AUDIENCES:
                alerts.append({"alert_id": uuid.uuid4().hex, "created_at": created, "run_id": state["run_id"],
                               "metric": h["metric"], "severity": h["severity"], "level": h["level"],
                               "label": h["label"], "peak_value": float(h["peak_value"]),
                               "peak_time": h["peak_time"], "threshold": float(h["threshold"]),
                               "hours_affected": h["hours_affected"], "audience": aud,
                               "message": f"{head} {adv[aud]}", "generated_by": generated_by,
                               "is_new": h["key"] in new_keys, "alert_key": h["key"]})
        get_store().write("alerts", pd.DataFrame(alerts))
    print(f"[alert] {len(hazards)} hazards ({len(new_keys)} new, advice={generated_by or '-'}): {[h['key'] for h in hazards]}")
    keep = generated_by in ("llm", "template")  # cache only freshly generated advice
    return {"hazards": hazards, "alerts": alerts, "new_alert_keys": new_keys, "llm_calls": calls,
            "alert_advice": advice if keep else prev.get("alert_advice", {}),
            "alert_advice_at": str(now) if keep else prev.get("alert_advice_at"),
            "alert_advice_by": ("llm" if generated_by.startswith("llm") else generated_by) if hazards else ""}
