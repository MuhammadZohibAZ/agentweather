"""Deep learning family: PyTorch LSTM that reads the last 24 hours and predicts all targets 24h ahead.

One network, two heads: 8 regression outputs (MSE on standardised targets) and 1 rain logit
(binary cross-entropy). Early stopping on the last 10% of the training period (still time-ordered).
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .. import config
from .classical import _post

REG = config.REGRESSION_TARGETS
SEQ_FEATURES = ["aqi", "temperature", "humidity", "dew_point", "precipitation", "pressure", "cloud_cover",
                "wind_speed", "wind_gusts", "wind_u", "wind_v", "uv_index", "pm2_5", "pm10", "o3", "no2",
                "so2", "co", "hour_sin", "hour_cos", "doy_sin", "doy_cos", "is_weekend"]


def _windows(arr: np.ndarray, L: int) -> np.ndarray:
    """(n, f) -> (n-L+1, L, f); window i ends at row i+L-1."""
    return np.lib.stride_tricks.sliding_window_view(arr, (L, arr.shape[1]))[:, 0]


class LSTMModel:
    name = "lstm"

    def __init__(self, hidden: int = 64, epochs: int = config.LSTM_EPOCHS, lr: float = 1e-3, batch: int = 256):
        self.hidden, self.epochs, self.lr, self.batch = hidden, epochs, lr, batch
        self.L = config.LSTM_SEQ_LEN

    def _net(self):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(s, n_in, hidden, n_out):
                super().__init__()
                s.lstm = nn.LSTM(n_in, hidden, batch_first=True)
                s.drop = nn.Dropout(0.1)
                s.head = nn.Linear(hidden, n_out)

            def forward(s, x):
                out, _ = s.lstm(x)
                return s.head(s.drop(out[:, -1]))

        return Net(len(SEQ_FEATURES), self.hidden, len(REG) + 1)

    def fit(self, X: pd.DataFrame, Y: pd.DataFrame):
        import torch

        torch.manual_seed(config.RANDOM_SEED)
        np.random.seed(config.RANDOM_SEED)
        torch.set_num_threads(4)
        self.x_scaler = StandardScaler().fit(X[SEQ_FEATURES].values)
        self.y_scaler = StandardScaler().fit(Y[[f"target_{t}" for t in REG]].dropna().values)
        xs = self.x_scaler.transform(X[SEQ_FEATURES].ffill().fillna(0).values).astype(np.float32)
        seq = _windows(xs, self.L)                               # aligned to rows L-1 .. n-1
        yreg = Y[[f"target_{t}" for t in REG]].values[self.L - 1:]
        yrain = Y["target_rain"].values[self.L - 1:]
        ok = ~(np.isnan(yreg).any(axis=1) | np.isnan(yrain))
        seq, yreg, yrain = seq[ok], self.y_scaler.transform(yreg[ok]).astype(np.float32), yrain[ok].astype(np.float32)

        split = int(len(seq) * 0.9)
        tx, ty, tr = map(torch.from_numpy, (np.ascontiguousarray(seq[:split]), yreg[:split], yrain[:split]))
        vx, vy, vr = map(torch.from_numpy, (np.ascontiguousarray(seq[split:]), yreg[split:], yrain[split:]))
        net = self._net()
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        mse, bce = torch.nn.MSELoss(), torch.nn.BCEWithLogitsLoss()

        def loss_fn(out, y, r):
            return mse(out[:, :-1], y) + 0.5 * bce(out[:, -1], r)

        best, best_state, patience = np.inf, None, 0
        self.history = []
        for epoch in range(self.epochs):
            net.train()
            perm = torch.randperm(len(tx))
            for i in range(0, len(tx), self.batch):
                idx = perm[i:i + self.batch]
                opt.zero_grad()
                loss = loss_fn(net(tx[idx]), ty[idx], tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                vloss = float(loss_fn(net(vx), vy, vr))
            self.history.append(vloss)
            if vloss < best - 1e-4:
                best, best_state, patience = vloss, copy.deepcopy(net.state_dict()), 0
            else:
                patience += 1
                if patience >= 4:
                    break
        net.load_state_dict(best_state)
        self.state_dict = {k: v.cpu() for k, v in net.state_dict().items()}
        print(f"[lstm] trained {len(self.history)} epochs, best inner-val loss {best:.4f}")
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        import torch

        out = pd.DataFrame(np.nan, index=X.index, columns=REG + ["rain"])
        if len(X) < self.L:
            return out
        net = self._net()
        net.load_state_dict(self.state_dict)
        net.eval()
        xs = self.x_scaler.transform(X[SEQ_FEATURES].ffill().fillna(0).values).astype(np.float32)
        with torch.no_grad():
            pred = net(torch.from_numpy(np.ascontiguousarray(_windows(xs, self.L)))).numpy()
        out.iloc[self.L - 1:, :len(REG)] = self.y_scaler.inverse_transform(pred[:, :-1])
        out.iloc[self.L - 1:, len(REG)] = 1 / (1 + np.exp(-pred[:, -1]))
        return _post(out)
