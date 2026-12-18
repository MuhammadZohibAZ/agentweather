"""ForecastBundle: every trained model + which one is used for each metric + drift reference stats.

The bundle is what goes into the Hopsworks Model Registry. Choosing the best model PER METRIC is
honest: e.g. the naive baseline may win for one metric and the LSTM for another.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .. import config


class ForecastBundle:
    def __init__(self, models: dict, chosen: dict, val_rmse: dict, reference: dict, meta: dict):
        self.models = models          # name -> fitted model
        self.chosen = chosen          # target -> model name
        self.val_rmse = val_rmse      # target -> validation RMSE of the chosen model (Drift Agent baseline)
        self.reference = reference    # data-drift reference distributions (see drift.py)
        self.meta = meta              # train_run_id, trained_at, val_skill, feature list...

    def predict_all(self, X: pd.DataFrame) -> dict[str, pd.DataFrame]:
        out = {}
        for name, m in self.models.items():
            try:
                out[name] = m.predict(X)
            except Exception as exc:
                print(f"[bundle] {name} predict failed: {exc}")
        return out

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Chosen model per target; falls back to the naive forecast where the chosen model has no value."""
        preds = self.predict_all(X)
        naive = preds["naive"]
        out = pd.DataFrame(index=X.index)
        for t in config.ALL_TARGETS:
            m = self.chosen.get(t, "naive")
            col = preds.get(m, naive).get(t, naive[t])
            out[t] = col.fillna(naive[t])
        return out

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "bundle.joblib", compress=3)
        return directory

    @staticmethod
    def load(directory: Path) -> "ForecastBundle":
        directory = Path(directory)
        files = list(directory.rglob("bundle.joblib"))
        if not files:
            raise FileNotFoundError(f"no bundle.joblib under {directory}")
        return joblib.load(files[0])


def skill_score(metrics: pd.DataFrame, chosen: dict) -> float:
    """Mean over targets of RMSE(chosen model) / RMSE(naive). < 1 means better than the baseline."""
    ratios = []
    for t, m in chosen.items():
        rm = metrics.loc[(metrics.target == t) & (metrics.model == m), "rmse"]
        rn = metrics.loc[(metrics.target == t) & (metrics.model == "naive"), "rmse"]
        if len(rm) and len(rn) and rn.iloc[0] > 0 and np.isfinite(rm.iloc[0]):
            ratios.append(rm.iloc[0] / rn.iloc[0])
    return float(np.mean(ratios)) if ratios else np.inf
