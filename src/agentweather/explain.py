"""Explainability with SHAP.

* Ridge: shap.LinearExplainer per target (exact SHAP values for a linear model).
* Random Forest: shap.TreeExplainer (exact, fast tree algorithm).
Values are converted back to the target's real units (e.g. AQI points, degrees C), so
"mean |SHAP| = 4.2" for a feature means: on average it moves the AQI forecast by 4.2 points.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

REG = config.REGRESSION_TARGETS


def _rows(values: np.ndarray, features: list[str], target: str, model: str, top: int = 25) -> list[dict]:
    imp = np.abs(values).mean(axis=0)
    order = np.argsort(imp)[::-1][:top]
    return [{"target": target, "model": model, "feature": features[i], "mean_abs_shap": float(imp[i]),
             "rank": int(r + 1)} for r, i in enumerate(order)]


def explain(models: dict, X_val: pd.DataFrame, out_dir: Path, sample: int = 300) -> pd.DataFrame:
    import shap

    rows = []
    Xs_sample = X_val.sample(min(sample, len(X_val)), random_state=config.RANDOM_SEED)

    ridge = models.get("ridge")
    if ridge is not None:
        Xs = ridge._x(Xs_sample)
        background = Xs[: min(200, len(Xs))]
        for j, t in enumerate(REG):
            ex = shap.LinearExplainer((ridge.reg.coef_[j], ridge.reg.intercept_[j]), background)
            sv = ex.shap_values(Xs) * ridge.y_scaler.scale_[j]
            rows += _rows(sv, ridge.features, t, "ridge")

    rf = models.get("random_forest")
    if rf is not None:
        Xs = rf._x(Xs_sample.iloc[:150])
        ex = shap.TreeExplainer(rf.reg)
        sv = np.asarray(ex.shap_values(Xs, check_additivity=False))
        if sv.ndim == 3 and sv.shape[0] == len(REG):    # older shap: (outputs, n, features)
            sv = np.moveaxis(sv, 0, -1)
        for j, t in enumerate(REG):
            vals = sv[:, :, j] * rf.y_scaler.scale_[j]
            rows += _rows(vals, rf.features, t, "random_forest")
            if t in ("aqi", "temperature"):
                _plot(vals, Xs, rf.features, t, out_dir)
        if rf.clf is not None:
            svc = np.asarray(shap.TreeExplainer(rf.clf).shap_values(Xs, check_additivity=False))
            vals = svc[1] if svc.ndim == 3 and svc.shape[0] == 2 else (svc[:, :, 1] if svc.ndim == 3 else svc)
            rows += _rows(vals, rf.features, "rain", "random_forest")
    return pd.DataFrame(rows)


def _plot(values, Xs, features, target, out_dir: Path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap

        out_dir.mkdir(parents=True, exist_ok=True)
        plt.figure()
        shap.summary_plot(values, Xs, feature_names=features, show=False, max_display=15)
        plt.title(f"SHAP: {target} (random forest), 24h ahead")
        plt.tight_layout()
        plt.savefig(out_dir / f"shap_{target}.png", dpi=110)
        plt.close("all")
    except Exception as exc:  # plotting must never break training
        print(f"[explain] plot failed: {exc}")
