"""Drift Agent: data drift + model drift -> drift log, team alert, and a retrain request.

Data drift  : PSI of the last 7 days of live features vs the same-month training distribution,
              with a per-feature threshold calibrated on historical weeks (see drift.py).
Model drift : RMSE of forecasts whose target time is in the last 72h vs the validation RMSE.
Retrain if  : >= 30% of monitored features drift, OR >= 2 metrics have live RMSE > 1.5x validation,
              and no drift-triggered retrain was requested in the last 20 hours (cooldown).
The retrain itself is started by GitHub Actions (hourly workflow reads `retrain=true`).
"""
from __future__ import annotations

import os
import uuid

import pandas as pd
import requests

from .. import config
from ..drift import data_drift, model_drift
from ..store import get_store, utcnow
from .forecast_agent import load_best_bundle


def _notify_team(text: str) -> None:
    print(f"::warning title=AgentWeather drift::{text}")  # GitHub Actions annotation
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(f"### Drift alert\n{text}\n")
    if config.TEAM_WEBHOOK_URL:
        try:  # Slack ("text") and Discord ("content") compatible
            requests.post(config.TEAM_WEBHOOK_URL, json={"text": text, "content": text}, timeout=10)
        except Exception as exc:
            print(f"[drift] webhook failed: {exc}")


def drift_node(state: dict) -> dict:
    now = pd.Timestamp(state["now"])
    feats = state["features"]
    live = feats.set_index(pd.DatetimeIndex(feats["timestamp"])).sort_index()
    live = live[live.index > now - pd.Timedelta(days=7)]
    bundle, _ = load_best_bundle()
    if bundle is None:
        print("[drift] no model yet -> skipped")
        return {"drift_events": [], "retrain_requested": False}

    dd = data_drift(bundle.reference, live)
    ledger = get_store().read("forecast_ledger", start=(now - pd.Timedelta(days=5)).to_pydatetime())
    md = model_drift(ledger, feats, bundle.val_rmse, now)

    share = sum(d["drifted"] for d in dd) / max(len(dd), 1)
    n_model = sum(d["drifted"] for d in md)
    triggered = share >= config.DATA_DRIFT_FEATURE_SHARE or n_model >= config.MODEL_DRIFT_MIN_METRICS
    last_req = (state.get("prev") or {}).get("last_retrain_request_at")
    cooldown = bool(last_req) and now - pd.Timestamp(last_req) < pd.Timedelta(hours=config.RETRAIN_COOLDOWN_H)
    retrain = triggered and not cooldown
    any_drift = any(d["drifted"] for d in dd + md)

    if triggered:
        action = "alert_team+retrain_requested" if retrain else "alert_team(retrain_cooldown)"
    elif any_drift:
        action = "alert_team"
    else:
        action = "none"

    created = utcnow()
    rows = []
    for kind, items in (("data", dd), ("model", md)):
        for d in items:
            rows.append({"event_id": uuid.uuid4().hex, "created_at": created, "run_id": state["run_id"],
                         "metric": d["metric"], "drift_type": kind, "score": float(d["score"]),
                         "threshold": float(d["threshold"]), "drifted": d["drifted"],
                         "action": action if d["drifted"] else "none",
                         "detail": (f"ks_p={d.get('ks_pvalue', float('nan')):.3g}" if kind == "data"
                                    else f"live_rmse={d['live_rmse']:.3f} val_rmse={d['val_rmse']:.3f} n={d['n']}")})
    get_store().write("drift_log", pd.DataFrame(rows))

    if any_drift:
        drifted = [f"{r['drift_type']}:{r['metric']}={r['score']:.2f}" for r in rows if r["drifted"]]
        _notify_team(f"{config.CITY} drift detected ({action}): " + ", ".join(drifted))
    print(f"[drift] data drift share {share:.0%}, model-drift metrics {n_model}/{len(md)} -> {action}")
    return {"drift_events": rows, "retrain_requested": retrain}
