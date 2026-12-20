"""Random walk and historical mean point baselines (wrapped by ResidualT for their distribution).

# REQ: SPEC-§8.2-01, PAPER-§7.1-08
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.tchin.models.baselines.base import check_contiguous


class RandomWalk:
    """Random walk in log price: the h-day log return forecast is 0."""

    name = "rw"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        check_contiguous(X)
        self.input_columns_ = list(X.columns)
        self.converged_, self.n_iter_ = True, 0

    def predict_point(self, X: pd.DataFrame) -> np.ndarray:
        check_contiguous(X)
        return np.zeros(len(X))


class HistoricalMean:
    """Mean of the training labels y_h (the OOS R² benchmark of SPEC-§8.1-09)."""

    name = "hist_mean"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        check_contiguous(X)
        self.input_columns_ = list(X.columns)
        yv = y.reindex(X.index).dropna()
        if yv.empty:
            raise ValueError("no training labels")
        self.mean_ = float(yv.mean())
        self.converged_, self.n_iter_ = True, 0

    def predict_point(self, X: pd.DataFrame) -> np.ndarray:
        check_contiguous(X)
        return np.full(len(X), self.mean_)
