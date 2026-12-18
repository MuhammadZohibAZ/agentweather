"""Model families. Every model implements:

    fit(features_df, targets_df)   # rows aligned, hourly DatetimeIndex
    predict(features_df) -> DataFrame with one column per target it supports (aligned index)

Families (brief requirement: at least three different families + naive baseline):
    naive          value 24h before the target time (= current value at forecast origin)
    ridge          classical ML: standardised linear model, L2-regularised (+ logistic regression for rain)
    random_forest  classical ML: tree ensemble (+ RF classifier for rain)
    sarimax        statistical: ARIMA errors + daily Fourier seasonality, 24-step-ahead from the Kalman state
    lstm           deep learning: PyTorch LSTM over the last 24 hours
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

from .. import config


def regression_metrics(y_true, y_pred) -> dict:
    m = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = np.asarray(y_true)[m], np.asarray(y_pred)[m]
    if len(yt) == 0:
        return {"rmse": np.nan, "mae": np.nan, "r2": np.nan, "n": 0}
    return {"rmse": float(np.sqrt(mean_squared_error(yt, yp))), "mae": float(mean_absolute_error(yt, yp)),
            "r2": float(r2_score(yt, yp)) if np.var(yt) > 0 else np.nan, "n": int(len(yt))}


def classification_metrics(y_true, p_pred) -> dict:
    """For the rain probability: RMSE of a probability = sqrt(Brier score). AUC when both classes exist."""
    out = regression_metrics(y_true, p_pred)
    m = ~(np.isnan(y_true) | np.isnan(p_pred))
    yt = np.asarray(y_true)[m]
    out["auc"] = float(roc_auc_score(yt, np.asarray(p_pred)[m])) if len(np.unique(yt)) == 2 else np.nan
    return out


def circular_mae_deg(true_deg, pred_deg) -> float:
    d = np.abs((np.asarray(pred_deg) - np.asarray(true_deg) + 180) % 360 - 180)
    return float(np.nanmean(d))


class NaiveModel:
    """Persistence baseline: forecast(t+24) = observation(t), i.e. the value 24h before the target time."""

    name = "naive"

    def fit(self, X, Y):
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for t in config.REGRESSION_TARGETS:
            out[t] = X[t]
        out["rain"] = (X["precipitation"] >= config.RAIN_THRESHOLD_MM).astype(float)
        return out
