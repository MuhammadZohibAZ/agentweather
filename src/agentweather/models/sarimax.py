"""Statistical family: SARIMAX(2,0,1)(1,0,1,24) with daily Fourier terms as exogenous regressors.

* Fourier terms (2 sine/cosine pairs) model the AVERAGE daily cycle.
* The seasonal AR/MA part at lag 24 links today's hour to the same hour yesterday. Without it the
  ARIMA errors die out after a few hours and a 24h-ahead forecast collapses to the average daily
  curve (tested: validation RMSE was 30-50% worse without it, see docs/REPORT.md).

Why the manual forecast: statsmodels' .forecast() gives forecasts from ONE origin. We need a
24-hour-ahead forecast from EVERY hour (1000+ validation origins). For a linear state-space model
the h-step forecast from origin t is  y(t+h|t) = Z T^h a(t|t) + (sum of T^j c) + beta'exog(t+h),
so all origins are computed at once from the Kalman filtered states. Verified against
.forecast() in tests/test_models.py.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .. import config
from .classical import _post

ORDER = (2, 0, 1)
SEASONAL = (1, 0, 1, 24)


def fourier(index: pd.DatetimeIndex, k: int = 2) -> np.ndarray:
    hours = (index - pd.Timestamp("1970-01-01")) / pd.Timedelta("1h")
    cols = []
    for i in range(1, k + 1):
        cols += [np.sin(2 * np.pi * i * hours / 24), np.cos(2 * np.pi * i * hours / 24)]
    return np.column_stack(cols)


def h_step_forecasts(y: pd.Series, params: np.ndarray, h: int, order=ORDER, seasonal=SEASONAL) -> pd.Series:
    """y(t+h | data up to t) for every t in y.index, given fitted params."""
    exog = fourier(y.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = SARIMAX(y.values, exog=exog, order=order, seasonal_order=seasonal, trend="c")
        res = mod.filter(params)
    fr = res.filter_results
    T = fr.transition[:, :, 0]
    Z = fr.design[:, :, 0]
    c = fr.state_intercept[:, 0]
    A = fr.filtered_state.copy()                       # a(t|t), shape (k_states, n)
    for _ in range(h):
        A = T @ A + c[:, None]
    beta = params[mod.param_names.index("x1"): mod.param_names.index("x1") + exog.shape[1]]
    future_exog = fourier(y.index + pd.Timedelta(hours=h))
    yhat = (Z @ A).ravel() + future_exog @ beta
    return pd.Series(yhat, index=y.index)


class SarimaxModel:
    name = "sarimax"

    def fit(self, X: pd.DataFrame, Y=None):
        recent = X.iloc[-config.SARIMAX_TRAIN_DAYS * 24:]
        self.order, self.seasonal = ORDER, SEASONAL  # stored so old saved models keep working
        self.params = {}
        for t in config.REGRESSION_TARGETS:
            y = recent[t].astype(float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = SARIMAX(y.values, exog=fourier(y.index), order=ORDER, seasonal_order=SEASONAL,
                              trend="c").fit(disp=False, maxiter=60)
            self.params[t] = res.params
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for t, p in self.params.items():
            out[t] = h_step_forecasts(X[t].astype(float).ffill(), p, config.HORIZON_H,
                                      getattr(self, "order", (2, 0, 1)), getattr(self, "seasonal", (0, 0, 0, 0)))
        # the first ~3 days are the Kalman filter "burn-in" (diffuse start) -> unreliable
        out.iloc[:72] = np.nan
        return _post(out)  # SARIMAX has no rain-probability output (rain is binary)
