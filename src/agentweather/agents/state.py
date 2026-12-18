"""Shared LangGraph state. Every node reads what it needs from it and returns a partial update.

`llm_calls` and `errors` use an `operator.add` reducer, so each node APPENDS to them instead of
overwriting what earlier nodes wrote. The lasting parts (alert keys, last report time, last retrain
request) are saved to the agent_run_state feature group at the end of each run and loaded at the
start of the next one, next to the Forecast Ledger.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

import pandas as pd


class AgentState(TypedDict, total=False):
    run_id: str
    now: pd.Timestamp
    mode: str                         # "hourly"
    features: pd.DataFrame            # latest feature window from the feature pipeline
    prev: dict                        # persisted state from the previous run
    model_version: str
    model_chosen: dict
    forecasts: pd.DataFrame           # index target_time, columns = metrics (next 24h)
    hazards: list[dict]
    alerts: list[dict]
    new_alert_keys: list[str]
    alert_advice: dict                # cached LLM advice per hazard key (saves Groq quota)
    alert_advice_at: str
    alert_advice_by: str
    report: dict
    report_reason: str
    drift_events: list[dict]
    retrain_requested: bool
    llm_calls: Annotated[list[dict], operator.add]
    errors: Annotated[list[str], operator.add]
