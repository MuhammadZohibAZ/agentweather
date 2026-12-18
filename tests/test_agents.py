"""End-to-end agent graph on synthetic data, plus the LLM fallback chain, fully offline."""
import json

import pandas as pd

from agentweather import config, features, llm
from agentweather.agents.graph import build_graph
from agentweather.store import get_store
from conftest import synthetic_raw


class FakeResp:
    def __init__(self, status, payload):
        self.status_code, self._p, self.text = status, payload, json.dumps(payload)

    def json(self):
        return self._p


def test_llm_falls_back_through_models(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "test")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    answers = [FakeResp(500, {"error": "down"}),                                     # primary attempt 1
               FakeResp(200, {"choices": [{"message": {"content": "not json"}}]}),  # primary attempt 2
               FakeResp(200, {"choices": [{"message": {"content": '{"ok": "yes"}'}}], "usage": {"total_tokens": 9}})]
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: answers.pop(0))
    data, recs = llm.call_json("t", "sys", "prompt", lambda d: "ok" in d)
    assert data == {"ok": "yes"}
    assert [r["status"] for r in recs] == ["error", "error", "success"]
    assert recs[-1]["model"] == config.GROQ_FALLBACK_MODEL


def test_llm_all_fail_returns_none(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "test")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(429, {"error": "rate limit"}))
    data, recs = llm.call_json("t", "sys", "prompt", lambda d: True)
    assert data is None and len(recs) == 4 and all(r["status"] == "error" for r in recs)


def test_graph_runs_without_model_or_keys():
    raw = synthetic_raw(24 * 10)
    raw.iloc[-30:, raw.columns.get_loc("om_pm2_5")] = 120.0   # make AQI hazardous -> alerts
    feats, _ = features.build(raw)
    now = pd.Timestamp(feats["timestamp"].iloc[-1])
    g = build_graph()
    out = g.invoke({"run_id": "test1", "now": now, "features": feats, "llm_calls": [], "errors": []})
    assert len(out["forecasts"]) == 24
    assert any(h["metric"] == "aqi" for h in out["hazards"])
    assert out["report"]["generated_by"] == "template"          # no Groq key -> fallback
    store = get_store()
    assert len(store.read("forecast_ledger")) == 24 * 10       # 9 targets + wind direction
    assert set(store.read("alerts")["audience"]) == {"general_public", "sensitive_groups", "outdoor_workers"}
    assert not store.read("agent_failure_log").empty            # missing key is logged as a failure
    # second run: state restored, no new alerts -> report skipped
    out2 = g.invoke({"run_id": "test2", "now": now + pd.Timedelta(hours=1), "features": feats, "llm_calls": [], "errors": []})
    assert out2["prev"]["run_id"] == "test1" and out2["new_alert_keys"] == [] and not out2.get("report")


def test_cities_are_isolated():
    """Two cities through the same graph: each only sees its own data, state and alerts."""
    g = build_graph()
    for city, pm in (("Karachi", 120.0), ("Colombo", 5.0)):
        config.use_city(city)
        raw = synthetic_raw(24 * 10)
        raw.iloc[-30:, raw.columns.get_loc("om_pm2_5")] = pm
        feats, _ = features.build(raw)
        g.invoke({"run_id": f"t_{city}", "now": pd.Timestamp(feats["timestamp"].iloc[-1]), "features": feats,
                  "llm_calls": [], "errors": []})
    store = get_store()
    led = store.read("forecast_ledger", city="all")
    assert set(led.city) == {"Karachi", "Colombo"}
    config.use_city("Colombo")
    assert set(store.read("forecast_ledger").city) == {"Colombo"}            # default = active city only
    assert store.read("agent_run_state")["run_id"].tolist() == ["t_Colombo"]
    config.use_city("Karachi")
    assert "aqi" in set(store.read("alerts").metric)                          # Karachi polluted -> AQI alert
    files = (config.LOCAL_STORE_DIR / "forecast_ledger").iterdir()
    assert {f.name for f in files} == {"karachi", "colombo"}                  # partitioned per city


def test_failed_hopsworks_writes_are_repaired_by_sync(tmp_path):
    """A direct write or model upload that fails (network drop) is re-sent by the next sync."""
    class FlakyHops:
        def __init__(self):
            self.up, self.writes, self.models = False, [], []

        def write(self, name, df, wait=False, materialize=True):
            if not self.up:
                raise ConnectionError("dns failure")
            self.writes.append((name, len(df)))

        def materialize(self, names, parallel=2):
            self.jobs = getattr(self, "jobs", 0) + 1
            return {n: "failed: exceeded quota" if self.jobs == 1 else "ok" for n in names}

        def save_model(self, local_dir, metrics, description, name=None):
            if not self.up:
                raise ConnectionError("dns failure")
            self.models.append((name or config.MODEL_NAME, metrics["promoted_at"]))
            return 7

    s = get_store()
    s.hops = FlakyHops()
    s.write("model_metrics", pd.DataFrame({"train_run_id": ["r1"], "target": ["aqi"], "model": ["ridge"],
                                           "created_at": [pd.Timestamp("2026-12-01")], "rmse": [1.0]}), direct=True)
    d = tmp_path / "m"
    d.mkdir()
    (d / "x.txt").write_text("model")
    label = s.save_model(d, 0.9, "test")
    assert label.startswith("m") and s.mirror.sync_state()["pending"] == ["model_metrics"]
    s.hops.up = True
    out = s.sync_to_hopsworks(force=True)                         # upload ok, but the job hits the CPU quota
    assert out["tables"]["model_metrics"] == "failed" and s.mirror.sync_state()["pending"] == ["model_metrics"]
    out = s.sync_to_hopsworks(force=True)                         # next sync: job runs, table no longer pending
    assert ("model_metrics", 1) in s.hops.writes
    assert out["tables"]["registry_repaired"] == []               # already repaired by the first sync
    assert s.mirror.sync_state()["pending"] == [] and s.mirror.champion()[1]["label"] == "7"
    assert s.repair_registry() == []                              # idempotent: nothing left to repair
