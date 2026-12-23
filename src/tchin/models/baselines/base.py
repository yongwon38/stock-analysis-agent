"""Baseline interface, the single shared input transform and the residual Student-t wrapper.

# REQ: SPEC-§8.2-01, PAPER-§7.1-08 (P0: same input, cutoff, period, horizon)
# REQ: SPEC-§1.2-06, PAPER-§2.2-04 (scalers fit on the training fold only)

Predict contract (Task 9's runner relies on it):
- One model instance handles one horizon h (direct per-horizon models). h comes from ``params["horizon"]``
  or from the target name ``y_h{h}``.
- ``X`` is the output of ``prepare_X`` on the full snapshot, cut only with ``slice_block``. ``prepare_X`` records each row's integer
  position in the snapshot; ``fit`` and ``predict`` raise ValueError unless X is one contiguous block of the
  master calendar in snapshot order (purge-gap rows included: their features are real, only labels masked).
- ``fit(X, y)``: X is the contiguous block of rows available by the train cutoff. ``y`` is aligned to X; NaN
  labels (unexpired / masked) are skipped as targets, but their rows still serve as history.
- ``predict(X)`` returns one distribution row per X row; row t only uses rows <= t of the same block.
  Earlier rows of X act as history: loc is NaN where history inside X is insufficient (and, for ARIMAX, at or
  before the last training label). The runner passes e.g. fold start .. segment end and slices its rows.
- Every fitted model exposes ``converged_`` (bool) and ``n_iter_``; closed-form models report True.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
SEEDED_MODELS: tuple[str, ...] = ("lgbm", "xgb")  # stochastic (row/column subsampling) tree models
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[4] / "configs" / "baseline.yaml"
DF_MIN, DF_MAX = 2.05, 1000.0
WINSOR_Q_LO, WINSOR_Q_HI = 0.005, 0.995  # REQ: SPEC-§1.2-06, PAPER-§2.2-04 (train-fold winsorization)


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
    # REQ: SPEC-§8.2-11 — models trained with several seeds (point forecast = mean over seeds)
    seeds: dict[str, tuple[int, ...]] = field(default_factory=dict)


def load_baseline_config(path: str | Path | None = None) -> BaselineConfig:
    p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg = BaselineConfig(
        lookback=int(raw["lookback"]),
        lags=tuple(int(x) for x in raw["lags"]),
        models={k: [dict(c or {}) for c in v] for k, v in raw["models"].items()},
        seeds={k: tuple(int(s) for s in v) for k, v in (raw.get("seeds") or {}).items()},
    )
    if min(cfg.lags) < 0 or max(cfg.lags) >= cfg.lookback:
        raise ValueError("lags must lie inside the lookback window [0, L)")
    for name, seeds in cfg.seeds.items():
        if name not in SEEDED_MODELS:
            raise ValueError(f"seeds given for {name!r}; only {SEEDED_MODELS} take a seed list")
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError(f"seed list for {name!r} must be non-empty and distinct")
        if any("seed" in c for c in cfg.models.get(name, [])):
            raise ValueError(f"{name!r} has a seed list; its configs must not also set 'seed'")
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


def prepare_X(df: pd.DataFrame, train_index, feature_columns: Sequence[str] | None = None,
              winsorize: bool = True) -> pd.DataFrame:
    """The single input transform shared by every baseline (design §8.5, ruling R2).

    - every numeric non-``__mask`` column (values and ages) is winsorized: clipped on all rows to the
      0.005 / 0.995 quantiles of its non-NaN ``train_index`` values (bounds in ``clip_lo`` / ``clip_hi``);
    - mean/std come from the clipped ``train_index`` rows only (NaN skipped, ddof=0);
    - every numeric non-``__mask`` column is standardized (ages included); ``__mask`` columns stay 0/1;
    - zero-variance train columns use std 1; columns with no train observation carry no train
      information and become 0;
    - NaN is filled with 0 after standardizing.
    The stats are kept in ``out.attrs["prepare_X"]`` (``mean``/``std`` dicts) so models that forecast the
    Samsung return in standardized units can map back to log returns. ``winsorize=False`` skips the clip (train
    standardization only); it is used only on garch_t's path (see ``GARCHT``). ``position`` maps each row label to
    its integer position in ``df`` (pass the full snapshot) and ``row_positions`` holds those positions in row
    order. pandas copies attrs unchanged on ``.iloc``/``.loc``, so slice with ``slice_block`` (plain slicing
    leaves ``row_positions`` misaligned and models then raise).
    """
    # REQ: SPEC-§1.2-06, PAPER-§2.2-04
    if feature_columns is None:
        from src.tchin.data.features import select_feature_columns

        feature_columns = select_feature_columns(df)
    X = df[list(feature_columns)].astype(float)
    train = X.loc[train_index]
    scaled = [c for c in X.columns if not c.endswith(MASK_SUFFIX)]
    # REQ: SPEC-§1.2-06, PAPER-§2.2-04 — winsorization bounds from the training rows only: per column the
    # [WINSOR_Q_LO, WINSOR_Q_HI] quantiles (numpy.nanquantile, linear) of the non-NaN train values. Every row
    # is clipped to them; mean/std then come from the clipped train rows.
    tv = train[scaled].to_numpy(dtype=float)
    has_train = np.isfinite(tv).any(axis=0)
    lo = pd.Series(np.nan, index=scaled)
    hi = pd.Series(np.nan, index=scaled)
    if winsorize and has_train.any():  # REQ: SPEC-§1.2-06, SPEC-§8.2-01 (garch_t path passes False)
        q = np.nanquantile(tv[:, has_train], [WINSOR_Q_LO, WINSOR_Q_HI], axis=0)
        lo[np.asarray(scaled)[has_train]] = q[0]
        hi[np.asarray(scaled)[has_train]] = q[1]
    clipped = X[scaled].clip(lower=lo, upper=hi, axis=1)  # NaN bounds (untrained columns) leave values as is
    ctrain = clipped.loc[train_index]
    mean = ctrain.mean(skipna=True)
    std = ctrain.std(ddof=0, skipna=True)
    untrained = mean.isna()
    std = std.where(~(std.isna() | (std <= 0)), 1.0)
    mean = mean.fillna(0.0)
    out = X.copy()
    out[scaled] = (clipped - mean) / std
    out.loc[:, list(untrained[untrained].index)] = 0.0
    out = out.fillna(0.0)
    out.attrs["prepare_X"] = {
        # plain dict / tuple (not Series / ndarray): pandas compares attrs when concatenating
        "position": {label: i for i, label in enumerate(df.index.tolist())},
        "row_positions": tuple(range(len(df))),  # aligned with row order; kept aligned by slice_block
        "mean": {c: float(mean[c]) for c in scaled},
        "std": {c: float(std[c]) for c in scaled},
        # None for columns without any train observation (they are set to 0 above)
        "clip_lo": {c: (None if untrained[c] else float(lo[c])) for c in scaled},
        "clip_hi": {c: (None if untrained[c] else float(hi[c])) for c in scaled},
        "untrained": [c for c in scaled if untrained[c]],
        "winsorized": bool(winsorize),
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


_CONTIGUOUS_MSG = ("X must be one contiguous block of the master calendar in snapshot order, "
                   "taken from prepare_X output with slice_block")


def positions(X: pd.DataFrame) -> np.ndarray:
    """Snapshot positions of X's rows, in row order; ValueError if the row alignment was lost.

    Alignment holds when the row-ordered ``row_positions`` has one entry per row and agrees with the
    label -> position map for X's index (catches plain ``.iloc``/``.loc`` slices, reordering, gluing and
    ``reset_index`` relabelling).
    """
    meta = X.attrs.get("prepare_X")
    if not meta or "row_positions" not in meta or "position" not in meta:
        raise ValueError(f"row positions missing: {_CONTIGUOUS_MSG}")
    rp = meta["row_positions"]
    if len(rp) != len(X):
        raise ValueError(f"row alignment lost ({len(rp)} positions for {len(X)} rows): {_CONTIGUOUS_MSG}")
    pos = np.asarray(rp, dtype=np.int64)
    pos_map = meta["position"]
    by_label = np.array([pos_map.get(label, -1) for label in X.index.tolist()], dtype=np.int64)
    if not np.array_equal(pos, by_label):
        raise ValueError(f"row labels disagree with row positions: {_CONTIGUOUS_MSG}")
    return pos


def check_contiguous(X: pd.DataFrame) -> np.ndarray:
    """Positions of X's rows; ValueError unless they are one consecutive block in snapshot order."""
    if len(X) == 0:
        raise ValueError(f"empty X: {_CONTIGUOUS_MSG}")
    pos = positions(X)
    if len(pos) > 1 and not np.all(np.diff(pos) == 1):
        raise ValueError(_CONTIGUOUS_MSG)
    return pos


def slice_block(X: pd.DataFrame, start: int | None, stop: int | None) -> pd.DataFrame:
    """``X.iloc[start:stop]`` that keeps ``row_positions`` aligned (the only supported way to cut blocks)."""
    positions(X)  # X itself must be aligned
    out = X.iloc[start:stop]
    meta = dict(X.attrs["prepare_X"])
    meta["row_positions"] = tuple(meta["row_positions"][start:stop])
    out.attrs = {**X.attrs, "prepare_X": meta}
    return out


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

    scale and df are fit by MLE (location 0, df > 2.05). Default: training residuals y - ŷ_train (in-sample).
    ``set_residuals`` overrides them with externally supplied out-of-sample residuals (Task 9: the train-only
    fit's search-segment residuals). Result tables tag this ``dist_source="residual_t"`` (design §6).
    Ordering: ``fit`` always resets to the in-sample fit, so call ``set_residuals`` after the final refit;
    ``residual_source_`` ("in_sample" | "external") lets the runner assert "external" before scoring.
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

    @property
    def converged_(self) -> bool:
        return self.model.converged_

    @property
    def n_iter_(self):
        return self.model.n_iter_

    @property
    def seeds(self) -> tuple[int, ...]:
        """Seeds used by the point model: () for deterministic models without a seed."""
        if hasattr(self.model, "seeds"):
            return tuple(self.model.seeds)
        return (int(self.model.seed),) if hasattr(self.model, "seed") else ()

    def predict_seed_points(self, X: pd.DataFrame) -> np.ndarray | None:
        """(n_seeds, n_rows) per-seed point forecasts for seed-averaged models, else None."""
        if hasattr(self.model, "predict_seed_points"):
            return self.model.predict_seed_points(X)
        return None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.model.fit(X, y)
        yv = y.reindex(X.index).to_numpy(dtype=float)
        pred = self.model.predict_point(X)
        ok = np.isfinite(yv) & np.isfinite(pred)
        self.scale_, self.df_ = fit_residual_t(yv[ok] - pred[ok])
        self.residual_source_ = "in_sample"

    def set_residuals(self, residuals: np.ndarray) -> None:
        """Refit scale/df on external (out-of-sample) residuals; overrides the in-sample fit."""
        self.scale_, self.df_ = fit_residual_t(residuals)
        self.residual_source_ = "external"

    def predict(self, X: pd.DataFrame) -> Dist:
        loc = self.model.predict_point(X)
        n = loc.shape[0]
        return Dist("t", loc=loc, scale=np.full(n, self.scale_), df=np.full(n, self.df_))


# ---------------------------------------------------------------- seed averaging


class SeedAveraged:
    """One config fit once per seed on the same rows; the point forecast is the mean of the seed forecasts.

    # REQ: SPEC-§8.2-11 (at least 3 seeds). Selection scores, residuals and the residual-t fit all use the
    mean forecast (they go through ``predict_point``). ``converged_`` is True only if every seed converged.
    """

    def __init__(self, factory, seeds: Sequence[int]):
        self.seeds = tuple(int(s) for s in seeds)
        if not self.seeds:
            raise ValueError("SeedAveraged needs at least one seed")
        self.members = [factory(s) for s in self.seeds]
        self.name = self.members[0].name

    @property
    def input_columns_(self) -> list[str]:
        return self.members[0].input_columns_

    @property
    def converged_(self) -> bool:
        return all(bool(m.converged_) for m in self.members)

    @property
    def n_iter_(self) -> int:
        return int(max(int(m.n_iter_) for m in self.members))

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        for m in self.members:
            m.fit(X, y)

    def predict_seed_points(self, X: pd.DataFrame) -> np.ndarray:
        return np.vstack([np.asarray(m.predict_point(X), dtype=float) for m in self.members])

    def predict_point(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_seed_points(X).mean(axis=0)


# ---------------------------------------------------------------- factory


def build_baseline(name: str, params: dict) -> Baseline:
    """Unfitted baseline ``name`` with one config from configs/baseline.yaml (plus optional ``horizon``)."""
    from src.tchin.models.baselines import econometric, linear, naive, trees

    params = dict(params or {})
    horizon = params.pop("horizon", None)
    if name in ("elastic_net", "lgbm", "xgb"):
        lags = tuple(params.pop("lags", _default_config().lags))
    seeds = params.pop("seeds", None)
    if seeds is not None and name not in SEEDED_MODELS:
        raise ValueError(f"{name!r} does not take a seed list")
    if name in SEEDED_MODELS:
        if seeds is not None and "seed" in params:
            raise ValueError("pass either 'seed' or 'seeds', not both")
        if seeds is None and "seed" not in params:  # REQ: SPEC-§8.2-11 — default: the configured seed list
            seeds = _default_config().seeds.get(name)
        if seeds is not None:
            cls = trees.LGBMLag if name == "lgbm" else trees.XGBLag
            return ResidualT(SeedAveraged(lambda s: cls(lags=lags, seed=s, **params), seeds))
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
