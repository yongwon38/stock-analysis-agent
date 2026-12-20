"""Elastic Net on lagged features (tabular "lag" input, ruling R2).

# REQ: SPEC-§8.2-01, PAPER-§7.1-08
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet

from src.tchin.models.baselines.base import HistoryMixin, lag_matrix


class LagPointModel(HistoryMixin):
    """Shared fit/predict for point models on ``lag_matrix(X, lags)``; subclasses build ``self._make()``."""

    name = "lag"

    def __init__(self, lags: Sequence[int]):
        self.lags = tuple(int(x) for x in lags)

    def _make(self):  # pragma: no cover - abstract
        raise NotImplementedError

    def _transform_y(self, y: np.ndarray) -> np.ndarray:
        return y

    def _inverse_y(self, y: np.ndarray) -> np.ndarray:
        return y

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.input_columns_ = list(X.columns)
        L = lag_matrix(X, self.lags)
        yv = y.reindex(X.index).to_numpy(dtype=float)
        ok = np.isfinite(yv)
        if not ok.any():
            raise ValueError("no training labels")
        self.model_ = self._make()
        self.model_.fit(L.to_numpy()[ok], self._transform_y(yv[ok]))
        self._store_history(X, max(self.lags))

    def predict_point(self, X: pd.DataFrame) -> np.ndarray:
        Xc, n_prior = self._with_history(X[self.input_columns_])
        L = lag_matrix(Xc, self.lags).iloc[n_prior:]
        return self._inverse_y(np.asarray(self.model_.predict(L.to_numpy()), dtype=float))


class ElasticNetLag(LagPointModel):
    """sklearn ElasticNet; the target is standardized inside with training-label stats only."""

    name = "elastic_net"

    def __init__(self, lags, alpha: float, l1_ratio: float, max_iter: int = 5000, seed: int = 0):
        super().__init__(lags)
        self.alpha, self.l1_ratio, self.max_iter, self.seed = alpha, l1_ratio, max_iter, seed

    def _make(self):
        return ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, max_iter=self.max_iter,
                          random_state=self.seed, selection="cyclic")

    def _transform_y(self, y):
        self.y_mean_ = float(y.mean())
        self.y_std_ = float(y.std()) or 1.0
        return (y - self.y_mean_) / self.y_std_

    def _inverse_y(self, y):
        return self.y_mean_ + self.y_std_ * y
