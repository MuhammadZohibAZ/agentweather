"""Forecast Agent: latest features + best registry model -> next-24h forecast -> Forecast Ledger.

Trick to get a full 24-hour curve from a 24h-ahead model: apply it at each of the last 24 origins
(t-23 ... t). The forecast made at origin t-23 is for t+1, ..., the one made at t is for t+24.
Each value is a genuine 24h-ahead forecast issued with information available at its origin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..features import wind_direction_from_uv
from ..models import NaiveModel
from ..models.bundle import ForecastBundle
from ..store import get_store, utcnow

_BUNDLE_CACHE: dict = {}


def load_best_bundle() -> tuple[ForecastBundle | None, str]:
    """Champion bundle of the ACTIVE city (cached per city for the rest of the run)."""
    key = config.MODEL_NAME
    if key not in _BUNDLE_CACHE:
        path, meta = get_store().best_model_dir()
        bundle = ForecastBundle.load(path) if path is not None else None
        _BUNDLE_CACHE[key] = (bundle, str(meta.get("version", "")))
    return _BUNDLE_CACHE[key]


def forecast_node(state: dict) -> dict:
    feats = state["features"].copy()
    X = feats.set_index(pd.DatetimeIndex(feats["timestamp"], name="timestamp")).sort_index()
    errors = []
    try:
        bundle, version = load_best_bundle()
    except Exception as exc:
        bundle, version = None, ""
        errors.append(f"forecast: could not load model ({exc})")
    if bundle is None:
        errors.append("forecast: no registered model -> naive persistence forecast")
        preds = NaiveModel().predict(X)
        chosen, version = {t: "naive" for t in config.ALL_TARGETS}, "naive"
    else:
        preds = bundle.predict(X)
        chosen = bundle.chosen

    last = preds.iloc[-config.HORIZON_H:].copy()
    last["wind_direction"] = wind_direction_from_uv(last["wind_u"].values, last["wind_v"].values)
    origins = last.index
    targets_t = origins + pd.Timedelta(hours=config.HORIZON_H)
    fc = last.copy()
    fc.index = pd.DatetimeIndex(targets_t, name="target_time")
    fc["origin_time"] = origins

    made_at = utcnow()
    rows = []
    for metric in config.ALL_TARGETS + ["wind_direction"]:
        model_name = chosen.get(metric, "derived:wind_u,wind_v" if metric == "wind_direction" else "naive")
        for o, t, v in zip(origins, targets_t, last[metric].values):
            rows.append({"city": config.CITY, "origin_ts": int(pd.Timestamp(o).timestamp()), "origin_time": o,
                         "target_time": t, "metric": metric, "value": float(np.round(v, 4)),
                         "model_name": str(model_name), "model_version": str(version),
                         "run_id": state["run_id"], "made_at": made_at})
    get_store().write("forecast_ledger", pd.DataFrame(rows))
    print(f"[forecast] {config.CITY} model {version}: next 24h AQI max {fc['aqi'].max():.0f}, T {fc['temperature'].min():.1f}-{fc['temperature'].max():.1f}C")
    return {"forecasts": fc, "model_version": str(version), "model_chosen": chosen, "errors": errors}
