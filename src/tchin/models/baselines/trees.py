"""LGBM lag (spec and paper P0) and XGB lag (spec P0) on lagged features.

# REQ: SPEC-§8.2-01, PAPER-§7.1-08
CPU, n_jobs=1 inside a model; the experiment runner parallelizes across processes.
Boosting runs a fixed number of rounds (no stopping criterion), so converged_ is True and n_iter_ = n_estimators.
# REQ: SPEC-§8.2-11 — the factory wraps these in ``SeedAveraged`` with the configured seed list (configs/baseline.yaml).
"""
from __future__ import annotations

import lightgbm as lgb
import xgboost as xgb

from src.tchin.models.baselines.linear import LagPointModel


class LGBMLag(LagPointModel):
    name = "lgbm"

    def __init__(self, lags, num_leaves: int, learning_rate: float, n_estimators: int,
                 min_child_samples: int = 20, subsample: float = 1.0, colsample_bytree: float = 1.0,
                 seed: int = 0):
        super().__init__(lags)
        self.seed = int(seed)
        self.params = dict(num_leaves=num_leaves, learning_rate=learning_rate, n_estimators=n_estimators,
                           min_child_samples=min_child_samples, subsample=subsample,
                           subsample_freq=1 if subsample < 1.0 else 0, colsample_bytree=colsample_bytree,
                           random_state=seed, n_jobs=1, verbose=-1, deterministic=True,
                           force_row_wise=True)

    def _make(self):
        return lgb.LGBMRegressor(**self.params)


class XGBLag(LagPointModel):
    name = "xgb"

    def __init__(self, lags, max_depth: int, learning_rate: float, n_estimators: int,
                 min_child_weight: float = 1.0, subsample: float = 1.0, colsample_bytree: float = 1.0,
                 seed: int = 0, device: str = "cpu"):
        super().__init__(lags)
        self.seed = int(seed)
        self.params = dict(max_depth=max_depth, learning_rate=learning_rate, n_estimators=n_estimators,
                           min_child_weight=min_child_weight, subsample=subsample,
                           colsample_bytree=colsample_bytree, random_state=seed, n_jobs=1,
                           tree_method="hist", objective="reg:squarederror",
                           device=device)  # "cuda" = GPU (configs/baseline.yaml); tests use the CPU default

    def _make(self):
        return xgb.XGBRegressor(**self.params)
