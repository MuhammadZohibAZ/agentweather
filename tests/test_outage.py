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
