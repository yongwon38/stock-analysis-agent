"""Baseline interface, the single shared input transform and the residual Student-t wrapper.

# REQ: SPEC-§8.2-01, PAPER-§7.1-08 (P0: same input, cutoff, period, horizon)
# REQ: SPEC-§1.2-06, PAPER-§2.2-04 (scalers fit on the training fold only)

Conventions every baseline follows (Task 9's runner relies on them):
- One model instance handles one horizon h (direct per-horizon models). h comes from ``params["horizon"]``
  or from the target name ``y_h{h}``.
- ``X`` is the output of ``prepare_X`` with the snapshot's integer row index (one row per KRX trading day).
- ``fit(X, y)``: X holds rows whose features are available by the train cutoff. ``y`` is aligned to X; NaN
  labels (unexpired / masked) are skipped as targets, but their rows still serve as feature history.
- ``predict(X)`` returns one distribution row per input row. Row t only uses rows <= t. When X starts after
  the training rows, the stored training tail is prepended as history; for exact lags the caller should
  pass the contiguous history (e.g. all rows from the fold start) and select the rows it evaluates.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np
import pandas as pd
import yaml
from scipy import optimize, stats

from src.tchin.evaluation.calibration import Dist

MASK_SUFFIX = "__mask"
AGE_SUFFIX = "__age"
TARGET_RET = "kr_005930_close__ret"  # Samsung daily log return feature (log P_t / P_{t-1})
BATCH1: tuple[str, ...] = ("rw", "hist_mean", "elastic_net", "arimax", "var", "garch_t", "lgbm", "xgb")
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[4] / "configs" / "baseline.yaml"
DF_MIN, DF_MAX = 2.05, 1000.0


@runtime_checkable
class Baseline(Protocol):
    name: str
    dist_source: str  # "native" | "residual_t"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None: ...

    def predict(self, X: pd.DataFrame) -> Dist: ...


class PointModel(Protocol):
    name: str

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None: ...

    def predict_point(self, X: pd.DataFrame) -> np.ndarray: ...


# ---------------------------------------------------------------- config


@dataclass(frozen=True)
class BaselineConfig:
    lookback: int
    lags: tuple[int, ...]
    models: dict[str, list[dict]]


def load_baseline_config(path: str | Path | None = None) -> BaselineConfig:
    p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg = BaselineConfig(
        lookback=int(raw["lookback"]),
        lags=tuple(int(x) for x in raw["lags"]),
        models={k: [dict(c or {}) for c in v] for k, v in raw["models"].items()},
    )
    if min(cfg.lags) < 0 or max(cfg.lags) >= cfg.lookback:
        raise ValueError("lags must lie inside the lookback window [0, L)")
    return cfg


@lru_cache(maxsize=1)
def _default_config() -> BaselineConfig:
    return load_baseline_config()


def resolve_horizon(horizon: int | None, y: pd.Series) -> int:
    if horizon is not None:
        return int(horizon)
    name = str(y.name or "")
    if name.startswith("y_h") and name[3:].isdigit():
        return int(name[3:])
    raise ValueError("horizon unknown: pass params['horizon'] or name the target 'y_h{h}'")


# ---------------------------------------------------------------- shared input


def prepare_X(df: pd.DataFrame, train_index, feature_columns: Sequence[str] | None = None) -> pd.DataFrame:
    """The single input transform shared by every baseline (design §8.5, ruling R2).

    - mean/std come from ``train_index`` rows only (NaN skipped, ddof=0);
    - every numeric non-``__mask`` column is standardized (ages included); ``__mask`` columns stay 0/1;
    - zero-variance train columns use std 1; columns with no train observation carry no train
      information and become 0;
    - NaN is filled with 0 after standardizing.
    The stats are kept in ``out.attrs["prepare_X"]`` (``mean``/``std`` dicts) so models that forecast the
    Samsung return in standardized units can map back to log returns.
    """
    # REQ: SPEC-§1.2-06, PAPER-§2.2-04
    if feature_columns is None:
        from src.tchin.data.features import select_feature_columns

        feature_columns = select_feature_columns(df)
    X = df[list(feature_columns)].astype(float)
    train = X.loc[train_index]
    scaled = [c for c in X.columns if not c.endswith(MASK_SUFFIX)]
    mean = train[scaled].mean(skipna=True)
    std = train[scaled].std(ddof=0, skipna=True)
    untrained = mean.isna()
    std = std.where(~(std.isna() | (std <= 0)), 1.0)
    mean = mean.fillna(0.0)
    out = X.copy()
    out[scaled] = (X[scaled] - mean) / std
    out.loc[:, list(untrained[untrained].index)] = 0.0
    out = out.fillna(0.0)
    out.attrs["prepare_X"] = {
        "mean": {c: float(mean[c]) for c in scaled},
        "std": {c: float(std[c]) for c in scaled},
        "untrained": [c for c in scaled if untrained[c]],
    }
    return out


def ret_affine(X: pd.DataFrame) -> tuple[float, float]:
    """(mean, std) that map the standardized Samsung return back to log returns: r = mean + std * z."""
    stats_ = X.attrs.get("prepare_X")
    if not stats_ or TARGET_RET not in stats_["mean"]:
        raise ValueError(f"X must come from prepare_X and contain {TARGET_RET}")
    if TARGET_RET in stats_["untrained"]:
        raise ValueError(f"{TARGET_RET} has no training observations")
    return stats_["mean"][TARGET_RET], stats_["std"][TARGET_RET]


def lag_matrix(X: pd.DataFrame, lags: Sequence[int]) -> pd.DataFrame:
    """Features at lag positions within the lookback window: column ``{c}__lag{l}`` holds row t - l.

    Rows before the first available row (t - l < start) are 0, the same NaN rule as ``prepare_X``.
    Only backward shifts are used, so row t never depends on rows after t.
    """
    # REQ: SPEC-§1.2-02 (only information at or before t)
    parts = []
    for lag in lags:
        if lag < 0:
            raise ValueError("lags must be >= 0 (no future rows)")
        parts.append(X.shift(lag).add_suffix(f"__lag{lag}"))
    return pd.concat(parts, axis=1).fillna(0.0)


class HistoryMixin:
    """Keeps the last rows of the training X so a later predict block can see its own history."""

    _history: pd.DataFrame | None = None

    def _store_history(self, X: pd.DataFrame, n: int | None) -> None:
        self._history = X if n is None else X.iloc[max(len(X) - n, 0):]

    def _with_history(self, X: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        if self._history is None or len(X) == 0:
            return X, 0
        prior = self._history[self._history.index < X.index.min()]
        if len(prior) == 0:
            return X, 0
        return pd.concat([prior, X]), len(prior)


# ---------------------------------------------------------------- residual Student-t


def fit_residual_t(resid, df_min: float = DF_MIN, df_max: float = DF_MAX) -> tuple[float, float]:
    """MLE of a location-0 Student-t (scale, df) on residuals with df_min < df < df_max.

    df > 2.05 keeps the variance finite and the CRPS (needs df > 1) defined.
    """
    r = np.asarray(resid, dtype=float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        raise ValueError("no residuals")
    s0 = max(float(np.std(r)), 1e-12)

    def unpack(theta):
        s = np.exp(theta[0])
        df = df_min + (df_max - df_min) / (1.0 + np.exp(-theta[1]))
        return s, df

    def nll(theta):
        s, df = unpack(theta)
        return -(stats.t.logpdf(r / s, df).sum() - r.size * np.log(s))

    best = None
    for eta0 in (-6.0, -3.0, 0.0):  # df starts near 4, 9 and ~500
        res = optimize.minimize(nll, x0=[np.log(s0), eta0], method="Nelder-Mead",
                                options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    s, df = unpack(best.x)
    df = float(min(max(df, np.nextafter(df_min, np.inf)), df_max))
    return max(float(s), 1e-12), df


class ResidualT:
    """Gives a point model a predictive distribution: Student-t around its point forecast.

    scale and df are fit by MLE to the training residuals y - ŷ_train (location 0, df > 2.05).
    Result tables tag this ``dist_source="residual_t"`` ("잔차 보정 분포", design §6).
    """

    dist_source = "residual_t"

    def __init__(self, model: PointModel):
        self.model = model

    @property
    def name(self) -> str:
        return self.model.name

    @property
    def input_columns_(self) -> list[str]:
        return self.model.input_columns_

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.model.fit(X, y)
        yv = y.reindex(X.index).to_numpy(dtype=float)
        pred = self.model.predict_point(X)
        ok = np.isfinite(yv) & np.isfinite(pred)
        self.scale_, self.df_ = fit_residual_t(yv[ok] - pred[ok])

    def predict(self, X: pd.DataFrame) -> Dist:
        loc = self.model.predict_point(X)
        n = loc.shape[0]
        return Dist("t", loc=loc, scale=np.full(n, self.scale_), df=np.full(n, self.df_))


# ---------------------------------------------------------------- factory


def build_baseline(name: str, params: dict) -> Baseline:
    """Unfitted baseline ``name`` with one config from configs/baseline.yaml (plus optional ``horizon``)."""
    from src.tchin.models.baselines import econometric, linear, naive, trees

    params = dict(params or {})
    horizon = params.pop("horizon", None)
    if name in ("elastic_net", "lgbm", "xgb"):
        lags = tuple(params.pop("lags", _default_config().lags))
    if name == "rw":
        return ResidualT(naive.RandomWalk(**params))
    if name == "hist_mean":
        return ResidualT(naive.HistoricalMean(**params))
    if name == "elastic_net":
        return ResidualT(linear.ElasticNetLag(lags=lags, **params))
    if name == "lgbm":
        return ResidualT(trees.LGBMLag(lags=lags, **params))
    if name == "xgb":
        return ResidualT(trees.XGBLag(lags=lags, **params))
    if name == "arimax":
        return econometric.ARIMAX(**params)
    if name == "var":
        return ResidualT(econometric.VARModel(horizon=horizon, **params))
    if name == "garch_t":
        return econometric.GARCHT(horizon=horizon, **params)
    raise ValueError(f"unknown baseline {name!r}; expected one of {BATCH1}")
