"""Drift statistics.

Data drift: Population Stability Index (PSI) between the live feature distribution and the training
distribution, plus a two-sample Kolmogorov-Smirnov test as a second opinion.

Seasonality matters: comparing one winter week against two years of data would "detect drift"
every single week. So the reference is the training data from the SAME calendar month.

Weather is autocorrelated: a single week naturally covers only a narrow slice of a month, so a fixed
PSI threshold fires far too often (we measured 8 of 13 features "drifting" in an ordinary week).
The threshold is therefore CALIBRATED per feature and month: we compute the PSI of every historical
7-day window against its month's reference and use the 95th percentile (never below 0.3). Drift
then means "more unusual than 95% of the weeks seen in training".

PSI = sum_i (live_i - ref_i) * ln(live_i / ref_i) over quantile bins of the reference.
Rule of thumb: < 0.1 stable, 0.1-0.25 moderate, > 0.25 significant.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import config

EPS = 1e-4


WINDOW_H = 7 * 24


def build_reference(train: pd.DataFrame, bins: int = 10, sample: int = 1500) -> dict:
    """Per month and feature: quantile bin edges, reference proportions, calibrated threshold, KS sample."""
    ref = {}
    rng = np.random.default_rng(config.RANDOM_SEED)
    months = train.index.month
    day_ends = train.index[(train.index.hour == 23)]
    for m in range(1, 13):
        part = train[months == m]
        if len(part) < 200:
            part = train  # not enough data for this month: fall back to everything
        ends = [e for e in day_ends if e.month == m] or list(day_ends)
        ref[m] = {}
        for f in config.DRIFT_MONITORED_FEATURES:
            v = part[f].dropna().values
            edges = np.unique(np.quantile(v, np.linspace(0, 1, bins + 1))[1:-1])
            props = np.bincount(np.digitize(v, edges), minlength=len(edges) + 1) / len(v)
            col = train[f]
            hist_psi = [psi(edges, props, col.loc[e - pd.Timedelta(hours=WINDOW_H - 1): e].values)
                        for e in ends[::2]]
            hist_psi = [x for x in hist_psi if np.isfinite(x)]
            thr = max(config.PSI_THRESHOLD, float(np.quantile(hist_psi, 0.95))) if hist_psi else config.PSI_THRESHOLD
            ref[m][f] = {"edges": edges, "props": props, "threshold": thr,
                         "sample": rng.choice(v, size=min(sample, len(v)), replace=False)}
    return ref


def psi(edges: np.ndarray, ref_props: np.ndarray, live: np.ndarray) -> float:
    live = live[~np.isnan(live)]
    if len(live) == 0:
        return np.nan
    live_props = np.bincount(np.digitize(live, edges), minlength=len(edges) + 1) / len(live)
    r, l = np.clip(ref_props, EPS, None), np.clip(live_props, EPS, None)
    return float(np.sum((l - r) * np.log(l / r)))


def data_drift(reference: dict, live: pd.DataFrame) -> list[dict]:
    month = int(pd.Timestamp(live.index[-1]).month)
    ref = reference.get(month) or reference.get(str(month))
    out = []
    for f in config.DRIFT_MONITORED_FEATURES:
        if f not in live or f not in ref:
            continue
        r = ref[f]
        v = live[f].astype(float).values
        score = psi(r["edges"], r["props"], v)
        ks_p = float(ks_2samp(v[~np.isnan(v)], r["sample"]).pvalue) if np.isfinite(score) else np.nan
        thr = float(r.get("threshold", config.PSI_THRESHOLD))
        out.append({"metric": f, "score": score, "ks_pvalue": ks_p, "threshold": thr,
                    "drifted": bool(np.isfinite(score) and score > thr)})
    return out


def model_drift(ledger: pd.DataFrame, observed: pd.DataFrame, val_rmse: dict, now: pd.Timestamp) -> list[dict]:
    """Recent forecast RMSE (forecasts whose target time is in the last 72h) / validation RMSE."""
    out = []
    if ledger is None or ledger.empty:
        return out
    start = now - pd.Timedelta(hours=config.MODEL_DRIFT_WINDOW_H)
    led = ledger[(ledger.target_time > start) & (ledger.target_time <= now)]
    obs = observed[["timestamp"] + [c for c in config.REGRESSION_TARGETS if c in observed]]
    rain_obs = observed[["timestamp", "precipitation"]].assign(
        rain=(observed["precipitation"] >= config.RAIN_THRESHOLD_MM).astype(float))[["timestamp", "rain"]]
    for metric, base in val_rmse.items():
        sub = led[led.metric == metric]
        actual = rain_obs if metric == "rain" else obs[["timestamp", metric]] if metric in obs else None
        if actual is None or sub.empty:
            continue
        j = sub.merge(actual.rename(columns={"timestamp": "target_time", metric: "actual"}), on="target_time")
        j = j.dropna(subset=["actual", "value"])
        if len(j) < config.MODEL_DRIFT_MIN_PAIRS or not base or not np.isfinite(base):
            continue
        rmse = float(np.sqrt(np.mean((j["value"] - j["actual"]) ** 2)))
        ratio = rmse / base
        out.append({"metric": metric, "score": ratio, "live_rmse": rmse, "val_rmse": float(base), "n": int(len(j)),
                    "threshold": config.MODEL_DRIFT_RATIO,
                    "drifted": bool(ratio > config.MODEL_DRIFT_RATIO)})
    return out
