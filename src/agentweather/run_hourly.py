"""Hourly entry point used by GitHub Actions: for every city, the feature pipeline then the agent graph.

    python -m agentweather.run_hourly [--cities Karachi,Lahore]

Cities run one after another through the same code (config.use_city). A failure in one city is
logged and the other cities still run. Hopsworks is synced once at the end, for all cities.
"""
from __future__ import annotations

import argparse
import os
import time

from . import config, feature_pipeline
from .agents.graph import build_graph
from .store import get_store, utcnow

OK_STATUSES = ("success", "fallback_template", "cached")


def run_city(graph, city: str) -> dict:
    config.use_city(city)
    data = feature_pipeline.hourly()
    run_id = f"run_{config.slug(city)}_{utcnow():%Y%m%d_%H%M%S}"
    final = graph.invoke({"run_id": run_id, "now": data["now"], "mode": "hourly", "features": data["features"],
                          "llm_calls": [], "errors": list(data["source_errors"])})
    calls = final.get("llm_calls", [])
    print(f"[run] {city}: hazards={len(final.get('hazards', []))} report={'yes' if final.get('report') else 'no'} "
          f"llm_calls={len(calls)} failures={sum(c['status'] not in OK_STATUSES for c in calls)} "
          f"retrain={bool(final.get('retrain_requested'))}")
    for e in final.get("errors", []):
        print(f"    warning: {e}")
    return final


def main(cities: list[str] | None = None) -> dict:
    t0 = time.time()
    graph = build_graph()
    results, failed, retrain = {}, [], []
    for city in cities or config.CITIES:
        try:
            results[city] = run_city(graph, city)
            if results[city].get("retrain_requested"):
                retrain.append(city)
        except Exception as exc:  # one city must never stop the others
            failed.append(city)
            print(f"::error title=Hourly run failed::{city}: {exc}")
    sync = get_store().sync_to_hopsworks()        # batched, all cities, never fatal
    out = os.getenv("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"retrain={'true' if retrain else 'false'}\n")
            f.write(f"retrain_cities={','.join(retrain)}\n")
    print(f"[run] {len(results)}/{len(results) + len(failed)} cities ok in {time.time() - t0:.0f}s | "
          f"failed={failed} retrain={retrain} store={get_store().backend} hopsworks_sync={sync.get('status')}")
    if failed and not results:
        raise SystemExit("every city failed")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", default="")
    a = ap.parse_args()
    main([c.strip() for c in a.cities.split(",") if c.strip()] or None)
