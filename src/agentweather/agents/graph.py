"""The LangGraph graph: four agents as nodes of ONE graph sharing ONE state.

    START -> load_state -> forecast -> alert --(report needed?)--> report -> drift -> persist -> END
                                            \\------- no -------------------^
"""
from __future__ import annotations

import json

import pandas as pd
from langgraph.graph import END, START, StateGraph

from ..store import get_store, utcnow
from .alert_agent import alert_node
from .drift_agent import drift_node
from .forecast_agent import forecast_node
from .report_agent import report_node, should_report
from .state import AgentState


def load_state_node(state: dict) -> dict:
    """Restore what the previous run remembered (alert keys, last report, last retrain request)."""
    prev = {}
    hist = get_store().read("agent_run_state", start=(pd.Timestamp(state["now"]) - pd.Timedelta(days=3)).to_pydatetime())
    if not hist.empty:
        prev = json.loads(hist.sort_values("created_at").iloc[-1]["state_json"])
    print(f"[state] previous run: {prev.get('run_id', 'none')}")
    return {"prev": prev}


def route_after_alert(state: dict) -> str:
    return "drift" if should_report(state) == "skip" else "report"


def persist_node(state: dict) -> dict:
    store = get_store()
    calls = pd.DataFrame(state.get("llm_calls", []))
    if not calls.empty:
        calls["run_id"] = state["run_id"]
        store.write("agent_call_log", calls)
        failed = calls[~calls.status.isin(["success", "fallback_template", "cached"])]
        store.write("agent_failure_log", failed)
    prev = state.get("prev") or {}
    report = state.get("report") or {}
    snapshot = {
        "run_id": state["run_id"],
        "alert_keys": [h["key"] for h in state.get("hazards", [])],
        "last_report_at": str(report.get("created_at") or prev.get("last_report_at") or ""),
        "last_retrain_request_at": str(state["now"]) if state.get("retrain_requested") else prev.get("last_retrain_request_at", ""),
        "model_version": state.get("model_version", ""),
        "alert_advice": state.get("alert_advice", {}),
        "alert_advice_at": state.get("alert_advice_at"),
        "alert_advice_by": state.get("alert_advice_by", ""),
        "store_backend": get_store().backend,
        "hopsworks_error": get_store().hops_error,
        "errors": state.get("errors", []),
    }
    store.write("agent_run_state", pd.DataFrame([{
        "run_id": state["run_id"], "created_at": utcnow(), "state_json": json.dumps(snapshot, default=str),
        "n_alerts": len(state.get("hazards", [])), "report_written": bool(report),
        "retrain_requested": bool(state.get("retrain_requested")), "n_llm_calls": int(len(calls)),
        "n_llm_failures": int(0 if calls.empty else (~calls.status.isin(["success", "fallback_template", "cached"])).sum()),
    }]))
    return {}


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("load_state", load_state_node)
    g.add_node("forecast", forecast_node)
    g.add_node("alert", alert_node)
    g.add_node("report", report_node)
    g.add_node("drift", drift_node)
    g.add_node("persist", persist_node)
    g.add_edge(START, "load_state")
    g.add_edge("load_state", "forecast")
    g.add_edge("forecast", "alert")
    g.add_conditional_edges("alert", route_after_alert, {"report": "report", "drift": "drift"})
    g.add_edge("report", "drift")
    g.add_edge("drift", "persist")
    g.add_edge("persist", END)
    return g.compile()
