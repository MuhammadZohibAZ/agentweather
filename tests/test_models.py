import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from agentweather import drift
from agentweather.alert_rules import evaluate, heat_index_c
from agentweather.models.sarimax import ORDER, SEASONAL, fourier, h_step_forecasts


def test_vectorised_sarimax_matches_statsmodels():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2025-01-01", periods=24 * 20, freq="h")
    y = pd.Series(20 + 3 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 0.5, len(idx)), index=idx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(y.values, exog=fourier(idx), order=ORDER, seasonal_order=SEASONAL, trend="c").fit(disp=False, maxiter=30)
        manual = h_step_forecasts(y, res.params, 24)
        t = 300
        sub = y.iloc[: t + 1]
        r = SARIMAX(sub.values, exog=fourier(sub.index), order=ORDER, seasonal_order=SEASONAL, trend="c").filter(res.params)
        fc = r.forecast(24, exog=fourier(sub.index[-1] + pd.to_timedelta(np.arange(1, 25), "h")))
    assert abs(manual.iloc[t] - fc[-1]) < 1e-6


def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    edges = np.quantile(ref, np.linspace(0, 1, 11))[1:-1]
    props = np.bincount(np.digitize(ref, edges), minlength=10) / len(ref)
    assert drift.psi(edges, props, rng.normal(0, 1, 5000)) < 0.02
    assert drift.psi(edges, props, rng.normal(2, 1, 5000)) > 1.0


def test_model_drift_ratio():
    now = pd.Timestamp("2025-06-10 12:00")
    times = pd.date_range(now - pd.Timedelta(hours=47), now, freq="h")
    obs = pd.DataFrame({"timestamp": times, "temperature": 30.0, "precipitation": 0.0})
    ledger = pd.DataFrame({"target_time": times, "metric": "temperature", "value": 33.0})  # error 3
    out = drift.model_drift(ledger, obs, {"temperature": 1.0}, now)
    assert out[0]["metric"] == "temperature" and abs(out[0]["score"] - 3.0) < 1e-9 and out[0]["drifted"]


def test_alert_rules_levels():
    idx = pd.date_range("2025-06-01", periods=24, freq="h")
    fc = pd.DataFrame({"aqi": 80.0, "temperature": 30.0, "humidity": 50.0, "precipitation": 0.0, "rain": 0.1,
                       "uv_index": 3.0, "wind_speed": 10.0, "wind_u": 0.0, "wind_v": 0.0}, index=idx)
    assert evaluate(fc) == []
    fc.loc[idx[5], "aqi"] = 175
    fc.loc[idx[12], "uv_index"] = 11.5
    keys = {h["key"] for h in evaluate(fc)}
    assert {"aqi:warning", "uv_index:danger"} <= keys
    assert heat_index_c(35, 60) > 40  # hot + humid feels hotter
