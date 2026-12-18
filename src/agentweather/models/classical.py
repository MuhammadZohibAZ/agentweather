"""Classical ML: Ridge / logistic regression and Random Forest (regressor + classifier)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler

from .. import config
from ..features import feature_columns

REG = config.REGRESSION_TARGETS
NON_NEGATIVE = {"aqi", "precipitation", "uv_index", "wind_speed", "humidity"}


def _post(pred: pd.DataFrame) -> pd.DataFrame:
    for c in pred.columns:
        if c in NON_NEGATIVE:
            pred[c] = pred[c].clip(lower=0)
    if "humidity" in pred:
        pred["humidity"] = pred["humidity"].clip(upper=100)
    return pred


class _Tabular:
    """Shared plumbing: feature list, scaling of X and of the regression targets."""

    def _prep_fit(self, X: pd.DataFrame, Y: pd.DataFrame):
        self.features = feature_columns(X)
        rows = Y[[f"target_{t}" for t in config.ALL_TARGETS]].notna().all(axis=1)
        Xf, Yf = X.loc[rows, self.features].values, Y.loc[rows]
        self.x_scaler = StandardScaler().fit(Xf)
        self.y_scaler = StandardScaler().fit(Yf[[f"target_{t}" for t in REG]].values)
        return (self.x_scaler.transform(Xf),
                self.y_scaler.transform(Yf[[f"target_{t}" for t in REG]].values),
                Yf["target_rain"].values.astype(int))

    def _x(self, X: pd.DataFrame):
        return self.x_scaler.transform(X[self.features].ffill().fillna(0).values)


class RidgeModel(_Tabular):
    name = "ridge"

    def fit(self, X, Y):
        Xs, Ys, rain = self._prep_fit(X, Y)
        self.reg = RidgeCV(alphas=np.logspace(-2, 3, 12), alpha_per_target=True).fit(Xs, Ys)
        self.clf = LogisticRegression(C=0.5, max_iter=3000).fit(Xs, rain) if rain.min() != rain.max() else None
        self.rain_rate = float(rain.mean())
        return self

    def predict(self, X):
        Xs = self._x(X)
        out = pd.DataFrame(self.y_scaler.inverse_transform(self.reg.predict(Xs)), index=X.index, columns=REG)
        out["rain"] = self.clf.predict_proba(Xs)[:, 1] if self.clf is not None else self.rain_rate
        return _post(out)


class RandomForestModel(_Tabular):
    name = "random_forest"

    def fit(self, X, Y):
        Xs, Ys, rain = self._prep_fit(X, Y)
        seed = config.RANDOM_SEED
        # targets are standardised so that the multi-output split criterion weighs all metrics equally
        self.reg = RandomForestRegressor(n_estimators=60, max_depth=14, min_samples_leaf=4, max_features=0.4,
                                         n_jobs=-1, random_state=seed).fit(Xs, Ys)
        self.clf = (RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=10, n_jobs=-1,
                                           random_state=seed).fit(Xs, rain) if rain.min() != rain.max() else None)
        self.rain_rate = float(rain.mean())
        return self

    def predict(self, X):
        Xs = self._x(X)
        out = pd.DataFrame(self.y_scaler.inverse_transform(self.reg.predict(Xs)), index=X.index, columns=REG)
        out["rain"] = self.clf.predict_proba(Xs)[:, 1] if self.clf is not None else self.rain_rate
        return _post(out)
