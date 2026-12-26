"""An API outage must never erase data that is already stored."""
import pandas as pd
import pytest

from agentweather import feature_pipeline as fp
from agentweather import features
from agentweather.store import get_store
from conftest import synthetic_raw


def test_outage_keeps_stored_values_and_new_values_win():
    raw = synthetic_raw(24 * 10)
    get_store().write("raw_observations", features.raw_with_keys(raw))
    fetched = pd.DataFrame({"om_pm2_5": 77.0}, index=raw.index)          # weather source down, pollution source up
    out = fp._keep_known(fetched, raw.index[0], raw.index[-1])
    assert out["om_temperature"].notna().all() and (out["om_pm2_5"] == 77.0).all()
    assert len(out) == len(raw)


def test_no_weather_at_all_refuses_to_write():
    raw = synthetic_raw(24 * 10)
    with pytest.raises(RuntimeError, match="nothing written"):
        fp._keep_known(raw[["om_pm2_5"]], raw.index[0], raw.index[-1])


def test_backfill_reports_failed_city(monkeypatch):
    monkeypatch.setattr(fp, "_backfill_city", lambda *a: (_ for _ in ()).throw(RuntimeError("down")))
    assert fp.backfill(pd.Timestamp("2025-06-01").date(), cities=["Delhi"])["failed"] == ["Delhi"]


def test_failed_sync_is_not_retried_every_hour():
    from agentweather.store import utcnow

    s = get_store()
    s.hops = object()                                   # any use of it would raise
    s.mirror.save_sync_state({"last_sync": "2026-01-01", "last_attempt": str(utcnow())})
    assert s.sync_to_hopsworks()["status"] == "retry_later"


def test_fully_failed_sync_waits_a_day():
    """Frozen project (free credits used up): every table fails, so wait 24 h, not 2 h."""
    from agentweather.store import utcnow

    s = get_store()
    s.hops = object()
    four_h_ago = str(pd.Timestamp(utcnow()) - pd.Timedelta(hours=4))
    s.mirror.save_sync_state({"last_sync": "2026-01-01", "last_attempt": four_h_ago,
                              "last_result": {"alerts": "failed", "drift_log": "failed", "registry_repaired": []}})
    assert s.sync_to_hopsworks()["status"] == "retry_later"
    s.mirror.save_sync_state({"last_sync": "2026-01-01", "last_attempt": four_h_ago,
                              "last_result": {"alerts": 3, "drift_log": "failed"}})
    s.hops = None                                      # partly failed -> due again after 2 h
    assert s.sync_to_hopsworks()["status"] == "skipped"


def test_hopsworks_write_cleans_mixed_columns_from_the_mirror():
    """Delhi has an AQICN station column, Karachi has not: reading both leaves NaN in a text column."""
    from agentweather.store import HopsworksBackend

    store = get_store()
    ts = pd.Timestamp("2026-12-18")
    for city, extra in (("Karachi", {}), ("Delhi", {"aqicn_station": "Delhi US Embassy"})):
        store.write("raw_current", pd.DataFrame({"city": [city], "ts": [1], "timestamp": [ts], "ow_humidity": [50.0],
                                                 **{k: [v] for k, v in extra.items()}}))
    df = store.mirror.read("raw_current")
    assert df["aqicn_station"].isna().any()                  # this is what the sync really passes on
    sent = []

    class FG:
        name, columns, materialization_job = "raw_current", [], None

        def insert(self, d, write_options):
            sent.append(d)

    hw = HopsworksBackend.__new__(HopsworksBackend)
    hw._fgs = {"raw_current": FG()}
    hw.write("raw_current", df)
    assert sent[0]["aqicn_station"].map(type).eq(str).all()


def test_failed_materialization_job_is_run_once_more():
    from agentweather.store import HopsworksBackend

    class Job:
        config, runs = {}, 0

        def get_executions(self):
            return []

        def run(self, args, await_termination):
            self.runs += 1
            return type("Ex", (), {"success": self.runs > 1, "final_status": "FAILED"})()

    class FG:
        name, materialization_job = "alerts", Job()

    hw = HopsworksBackend.__new__(HopsworksBackend)
    hw._fgs = {"alerts": FG()}
    assert hw.materialize(["alerts"]) == {"alerts": "ok"} and FG.materialization_job.runs == 2


def test_cleanup_keeps_the_newest_model_versions(tmp_path):
    src = tmp_path / "m"
    src.mkdir()
    (src / "x").write_text("1")
    mirror = get_store().mirror
    for v in (9, 10, 11):
        mirror.save_model(src, {"version": str(v), "promoted_at": v})
    assert sorted(p.name.rsplit("_v", 1)[1] for p in (mirror.root / "models").iterdir()) == ["10", "11"]
