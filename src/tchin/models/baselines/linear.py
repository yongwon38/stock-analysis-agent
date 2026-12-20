"""Elastic Net on lagged features (tabular "lag" input, ruling R2).

# REQ: SPEC-§8.2-01, PAPER-§7.1-08
"""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet

from src.tchin.models.baselines.base import check_contiguous, lag_matrix


class LagPointModel:
    """Shared fit/predict for point models on ``lag_matrix(X, lags)`` over one contiguous block.

    Rows whose full lag window is not inside the block (the first ``max(lags)`` rows) are not used as
    training targets and get NaN predictions.
    """

    name = "lag"

    def __init__(self, lags: Sequence[int]):
        self.lags = tuple(int(x) for x in lags)

    def _make(self):  # pragma: no cover - abstract
        raise NotImplementedError

    def _transform_y(self, y: np.ndarray) -> np.ndarray:
        return y

    def _inverse_y(self, y: np.ndarray) -> np.ndarray:
        return y

    def _fit_estimator(self, est, Z: np.ndarray, y: np.ndarray) -> None:
        est.fit(Z, y)
        self.converged_, self.n_iter_ = True, getattr(est, "n_estimators", 0)

    def _lagged(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        check_contiguous(X)
        Z = lag_matrix(X, self.lags).to_numpy()
        has_history = np.arange(len(X)) >= max(self.lags)
        return Z, has_history

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.input_columns_ = list(X.columns)
        Z, has_history = self._lagged(X)
        yv = y.reindex(X.index).to_numpy(dtype=float)
        ok = np.isfinite(yv) & has_history
        if not ok.any():
            raise ValueError("no training labels with full lag history")
        self.model_ = self._make()
        self._fit_estimator(self.model_, Z[ok], self._transform_y(yv[ok]))

    def predict_point(self, X: pd.DataFrame) -> np.ndarray:
        Z, has_history = self._lagged(X[self.input_columns_])
        out = np.full(len(X), np.nan)
        if has_history.any():
            out[has_history] = self._inverse_y(np.asarray(self.model_.predict(Z[has_history]), dtype=float))
        return out


class ElasticNetLag(LagPointModel):
    """sklearn ElasticNet (random coordinate selection, seeded); target standardized with train-label stats.

    A sklearn ConvergenceWarning is captured into ``converged_ = False`` (not raised, not printed).
    """

    name = "elastic_net"

    def __init__(self, lags, alpha: float, l1_ratio: float, max_iter: int = 20000, seed: int = 0):
        super().__init__(lags)
        self.alpha, self.l1_ratio, self.max_iter, self.seed = alpha, l1_ratio, max_iter, seed

    def _make(self):
        return ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, max_iter=self.max_iter,
                          random_state=self.seed, selection="random")

    def _fit_estimator(self, est, Z, y):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            est.fit(Z, y)
        others = [w for w in caught if not issubclass(w.category, ConvergenceWarning)]
        for w in others:  # re-emit anything unexpected
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        self.converged_ = len(caught) == len(others)
        self.n_iter_ = int(est.n_iter_)

    def _transform_y(self, y):
        self.y_mean_ = float(y.mean())
        self.y_std_ = float(y.std()) or 1.0
        return (y - self.y_mean_) / self.y_std_

    def _inverse_y(self, y):
        return self.y_mean_ + self.y_std_ * y
