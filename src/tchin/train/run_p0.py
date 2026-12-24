"""P0 runner: nested walk-forward search -> confirm over the P0 baselines, with an experiment manifest.

# REQ: SPEC-§8.1-01, PAPER-§7.2-02 (train -> internal search (D) -> confirm (D) -> unused P; table = confirm only)
# REQ: SPEC-§8.1-04, SPEC-§4.1-06 (P locked: no P row reaches prepare_X, fit, predict or metrics)
# REQ: SPEC-§8.1-02, SPEC-§8.1-03, PAPER-§7.2-03 (label expiry / purge via segment_masks)
# REQ: SPEC-§8.2-01, PAPER-§7.1-08, PAPER-§7.2-01 (same input, cutoff, period, horizon for every baseline)
# REQ: SPEC-§8.1-06, SPEC-§8.1-07, SPEC-§8.1-08, PAPER-§7.2-04 (date-block bootstrap, HAC, block-length
#      sensitivity, non-overlapping auxiliary report)
# REQ: SPEC-§8.1-09, PAPER-§7.2-05 (metrics per horizon; R²_OOS vs the historical mean)
# REQ: SPEC-§8.1-10 (no cross-horizon averaging)
# REQ: SPEC-§9-06, PAPER-§재현성-03 (manifest: config, hashes, snapshot, seeds, code version; argv, clock/timing,
#      warnings, LF-normalized config hashes)
# REQ: SPEC-§8.2-11 (stochastic tree models: 3 seeds, forecast = mean of the seed forecasts)

Flow per model × horizon × fold (design §6, controller rulings R1–R6):
1. selection: ``prepare_X`` with train-row stats; fit every config on train samples (train mask & finite y);
   predict one contiguous block from the fold's train start through the search end; score on search samples.
   Criterion (pre-registered): residual-t models -> search MSE of loc; native-distribution models -> search
   mean NLL of their own distribution. Ties -> earliest config in baseline.yaml order. Per fold only.
   Only configs whose search fit converged are candidates; if none converged, every config is a candidate and
   the fold's selection record carries ``all_unconverged: true``. Seed-averaged models (lgbm, xgb) score their
   mean-over-seeds forecast and count as converged only if every seed converged.
2. refit: ``prepare_X`` with train ∪ search stats; refit the chosen config on train ∪ search rows whose label ends
   before confirm start and before p_start, with finite y (``refit_mask``).
3. residual-t models: ``set_residuals`` with the chosen config's out-of-sample search residuals from step 1,
   after the refit; ``residual_source_ == "external"`` is asserted.
4. confirm: predict one contiguous block from the train start through the confirm end; keep confirm samples.

CLI: ``python -m src.tchin.train.run_p0 --snapshot s0_v4 --batch 1 [--models ...] [--run-id ...] [--n-jobs N]``
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
import uuid
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src.tchin.config import SplitsConfig, load_splits
from src.tchin.evaluation import forecast as fc
from src.tchin.evaluation.bootstrap import (
    block_bootstrap_ci,
    block_len_sensitivity,
    hac_mean_test,
    non_overlapping_subsample,
)
from src.tchin.evaluation.calibration import Dist, coverage, crps, nll, pit
from src.tchin.models.baselines import (
    BATCH1,
    build_baseline,
    load_baseline_config,
    prepare_X,
    slice_block,
)
from src.tchin.models.baselines.base import TARGET_RET, fit_residual_t
from src.tchin.train import hybrid as hy
from src.tchin.train import manifest as mf
from src.tchin.train.walk_forward import Fold, assert_pre_p, label_mask, make_folds, segment_masks

REPO_ROOT = mf.REPO_ROOT
DEFAULT_BASELINE = REPO_ROOT / "configs" / "baseline.yaml"
TCHIN_GROUPS = REPO_ROOT / "configs" / "tchin_groups.yaml"
DEFAULT_SPLITS = REPO_ROOT / "configs" / "splits.yaml"
DEFAULT_DATA_ROOT = REPO_ROOT / "data"
DEFAULT_OUT_ROOT = REPO_ROOT / "experiments"

# Model registry: names the runner can build. Batch 2 (deep, GPU) runs sequentially in-process (n_jobs = 1).
# DLinear and PatchTST are deferred by the user (DEVIATIONS.md SPEC-§8.2-01, 2026-12-23).
DEEP_MODELS: tuple[str, ...] = ("tcn", "itransformer", "timexer")
REGISTRY: tuple[str, ...] = BATCH1 + DEEP_MODELS
LAG_MODELS: tuple[str, ...] = ("elastic_net", "lgbm", "xgb")  # build_baseline takes ``lags`` for these
BENCHMARK = "hist_mean"  # SPEC-§8.1-09 "역사 평균 대비"
PRIMARY_HORIZONS: tuple[int, ...] = (1, 60, 120)  # design §6 (SPEC-§8.1-09 example adopted as primary)
COVERAGE_LEVELS: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95)
SENSITIVITY_LENS: tuple[int, ...] = (5, 20, 60, 120)
N_BOOT, BOOT_SEED = 2000, 0
SEQUENTIAL_BATCHES = {2, 3}  # GPU, in-process
TCHIN_PREFIX = "tchin"       # batch 3 (configs/pure.yaml): T-CHIN variants, native Student-t

SELECTION_CRITERION = (
    "per fold, on that fold's own search segment only: residual_t models minimize search MSE of loc; "
    "native-distribution models (garch_t, arimax, tchin*) minimize search mean NLL of their native distribution; "
    "ties break to the earliest config in baseline.yaml order"
)
BLOCK_LEN_RULE = (
    "circular moving-block bootstrap on date-ordered loss differentials vs hist_mean, block_len = max(5, h), "
    "n_boot 2000, seed 0; HAC (Newey-West) with h; sensitivity at block_len 5, 20, 60, 120"
)
D_ONLY_TEXT = "확인 구간(D) 성적만 포함, P 미사용"
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
N_WARNING_MESSAGES = 5  # unique messages kept per warning category in the manifest

log = logging.getLogger(__name__)


def is_tchin(model: str) -> bool:
    return model.startswith(TCHIN_PREFIX)


# ---------------------------------------------------------------- context


@dataclass
class RunContext:
    frame: pd.DataFrame            # pre-P rows only, RangeIndex, labels ending in P set to NaN
    dates: pd.DatetimeIndex
    feature_columns: list[str]
    cfg: SplitsConfig
    folds: list[Fold]
    models: list[str]
    grids: dict[str, list[dict]]
    lags: tuple[int, ...]
    lookback: int
    dist_sources: dict[str, str]
    batch: int
    snapshot: dict
    baseline_path: Path
    splits_path: Path
    seeds: dict[str, tuple[int, ...]] = field(default_factory=dict)  # seed-averaged models only
    seed_columns: list[str] = field(default_factory=list)            # loc_seed{i} columns of predictions
    token: str = field(default_factory=lambda: uuid.uuid4().hex)
    panel: object | None = None       # fit_panel.PanelStore (configs/panel.yaml)
    panel_info: dict | None = None
    panel_rows: list = field(default_factory=list)  # confirm forecasts of every member and holdout stock
    hybrid_rows: list = field(default_factory=list)  # base config, lambda and shift checks per fold and horizon
    refit_days: tuple[int, ...] = ()  # extra refit schedules (configs/refit.yaml); () = one refit per fold

    @property
    def report_models(self) -> list[str]:
        """Models of the result tables: every model, then the same model under each extra refit schedule."""
        return [refit_name(m, d) for d in (0, *self.refit_days) for m in self.models]

    @property
    def horizons(self) -> tuple[int, ...]:
        return self.cfg.horizons


def refit_name(model: str, days: int) -> str:
    return f"{model}_refit{days}" if days else model


def sub_folds(fold: Fold, days: int) -> list[Fold]:
    """The confirm segment cut into ``days``-long pieces; the days before a piece join its fitting rows.

    The config stays the one chosen on the fold's own search segment. ``refit_mask`` on a piece keeps only
    labels that end before the piece starts, so each forecast uses what was known by then. 0 = the fold itself.
    """
    # REQ: SPEC-§8.1-01 (expanding), SPEC-§8.1-02, SPEC-§8.1-03, PAPER-§7.2-02
    if not days:
        return [fold]
    return [Fold(fold.fold_id, fold.train, fold.search.append(fold.confirm[:i]), fold.confirm[i : i + days])
            for i in range(0, len(fold.confirm), days)]


def _load_refit_days(baseline_path: Path) -> tuple[int, ...]:
    raw = yaml.safe_load(Path(baseline_path).read_text(encoding="utf-8")).get("refit_days") or []
    days = tuple(int(d) for d in raw)
    if any(d <= 0 for d in days) or len(set(days)) != len(days):
        raise ValueError(f"refit_days must be distinct positive integers: {raw}")
    return days


def cut_pre_p(frame: pd.DataFrame, cfg: SplitsConfig) -> pd.DataFrame:
    """Rows with trade_date < p_start only (ruling R1)."""
    # REQ: SPEC-§8.1-04
    keep = pd.DatetimeIndex(frame["trade_date"]) < pd.Timestamp(cfg.p_start)
    return frame.loc[np.asarray(keep)].reset_index(drop=True)


def plan_folds(dates: pd.DatetimeIndex, cfg: SplitsConfig) -> list[Fold]:
    """Walk-forward folds over ``dates``; refuses any date set that reaches P."""
    # REQ: SPEC-§8.1-04, PAPER-§7.2-02
    dates = pd.DatetimeIndex(dates)
    assert_pre_p(dates, cfg)
    folds = make_folds(dates, cfg)
    if not folds:
        raise ValueError("no walk-forward fold fits the pre-P dates with configs/splits.yaml")
    for f in folds:
        for seg in (f.train, f.search, f.confirm):
            assert_pre_p(seg, cfg)
    return folds


def _load_batches(baseline_path: Path) -> dict[int, list[str]]:
    raw = yaml.safe_load(Path(baseline_path).read_text(encoding="utf-8"))
    batches = raw.get("batches")
    if not batches:
        raise ValueError(f"{baseline_path} has no 'batches' mapping")
    return {int(k): list(v) for k, v in batches.items()}


def _resolve_models(batch: int, requested: Sequence[str] | None, batches: dict[int, list[str]]) -> list[str]:
    if batch not in batches:
        raise ValueError(f"unknown batch {batch}; baseline.yaml defines {sorted(batches)}")
    order = batches[batch]
    chosen = list(order) if not requested else list(requested)
    unknown = [m for m in chosen if m not in order]
    if unknown:
        raise ValueError(f"models {unknown} are not in batch {batch} ({order})")
    models = [m for m in order if m in chosen]
    if BENCHMARK not in models:  # the R²_OOS / NLL benchmark is always run (ruling R3)
        models.append(BENCHMARK)
    missing = [m for m in models if m not in REGISTRY and not is_tchin(m)]
    if missing:
        raise NotImplementedError(
            f"models {missing} have no implementation in the runner registry (dlinear and patchtst are deferred, "
            f"see DEVIATIONS.md SPEC-§8.2-01)")
    return models


def prepare_context(*, snapshot: str = "s0_v4", batch: int = 1, models: Sequence[str] | None = None,
                    baseline_path: str | Path = DEFAULT_BASELINE, splits_path: str | Path = DEFAULT_SPLITS,
                    data_root: str | Path = DEFAULT_DATA_ROOT) -> RunContext:
    baseline_path, splits_path, data_root = Path(baseline_path), Path(splits_path), Path(data_root)
    cfg = load_splits(splits_path)
    model_list = _resolve_models(int(batch), models, _load_batches(baseline_path))
    bcfg = load_baseline_config(baseline_path)

    manifest_path = data_root / "manifests" / f"{snapshot}.json"
    data_path = data_root / "clean" / snapshot / "dataset.parquet"
    snap_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sha = mf.sha256_file(data_path)
    if sha != snap_manifest["sha256"]:
        raise ValueError(f"snapshot sha256 mismatch for {data_path}: file {sha} != manifest {snap_manifest['sha256']}")
    if "p_start" in snap_manifest and str(snap_manifest["p_start"]) != cfg.p_start.isoformat():
        raise ValueError(f"p_start differs: snapshot manifest {snap_manifest['p_start']} vs splits {cfg.p_start}")

    raw = pd.read_parquet(data_path)
    raw_dates = pd.DatetimeIndex(raw["trade_date"])
    if not raw_dates.is_monotonic_increasing or not raw_dates.is_unique:
        raise ValueError("snapshot trade_date must be strictly increasing")
    frame = cut_pre_p(raw, cfg)  # REQ: SPEC-§8.1-04 — immediately, before anything else touches the rows
    dates = pd.DatetimeIndex(frame["trade_date"])
    assert_pre_p(dates, cfg)
    features = list(snap_manifest["feature_columns"])
    absent = [c for c in features + [f"y_h{h}" for h in cfg.horizons] if c not in frame.columns]
    if absent:
        raise ValueError(f"snapshot lacks columns {absent}")
    for h in cfg.horizons:  # labels whose end t+h lies in P are removed here (no P price reaches any fit)
        ok = label_mask(dates, h, pd.Timestamp(cfg.p_start))
        frame.loc[~ok, f"y_h{h}"] = np.nan
    folds = plan_folds(dates, cfg)

    seeds = {m: tuple(v) for m, v in bcfg.seeds.items() if m in model_list}
    n_seed_cols = max([len(v) for v in bcfg.seeds.values()], default=0)
    dist_sources = {m: "native" if is_tchin(m) else "residual_t" if m in DEEP_MODELS else build_baseline(m, _params(m, bcfg.models[m][0], cfg.horizons[0], bcfg.lags,
                                                 seeds.get(m))).dist_source
                    for m in model_list}
    panel_name = yaml.safe_load(baseline_path.read_text(encoding="utf-8")).get("panel")
    if any("panel_n" in g for m in model_list for g in bcfg.models[m]) and not panel_name:
        raise ValueError(f"{baseline_path}: panel_n needs a 'panel' entry")
    panel, panel_info = None, None
    if panel_name:
        from src.tchin.train.fit_panel import load_store

        panel, panel_info = load_store(panel_name, {"version": snapshot}, own_columns(features), dates, cfg.horizons,
                                       data_root)
    return RunContext(
        frame=frame, panel=panel, panel_info=panel_info, dates=dates, feature_columns=features, cfg=cfg, folds=folds, models=model_list,
        grids={m: bcfg.models[m] for m in model_list}, lags=bcfg.lags, lookback=bcfg.lookback, dist_sources=dist_sources,
        batch=int(batch),
        snapshot={"version": snapshot, "sha256": sha, "manifest_path": _rel(manifest_path),
                  "data_path": _rel(data_path), "rows_total": int(len(raw)), "rows_pre_p": int(len(frame))},
        baseline_path=baseline_path, splits_path=splits_path,
        seeds=seeds, seed_columns=[f"loc_seed{i}" for i in range(n_seed_cols)],
        refit_days=_load_refit_days(baseline_path),
    )


def own_columns(features: Sequence[str]) -> list[str]:
    """The target's own columns, replaced by each stock's own values in the panel."""
    return [c for c in features if c.startswith("kr_005930")]


def _rel(path: Path) -> str:
    """Repo-relative path when under the repo (manifests are committed), else the path as given."""
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def _params(model: str, params: dict, h: int, lags: tuple[int, ...], seeds=None) -> dict:
    p = dict(params)
    p["horizon"] = int(h)
    if model in LAG_MODELS:
        p["lags"] = tuple(lags)
    if seeds:  # REQ: SPEC-§8.2-11
        p["seeds"] = list(seeds)
    return p


# ---------------------------------------------------------------- per-unit work

_X_CACHE: dict = {}


def _prepared(ctx: RunContext, fold: Fold, kind: str, winsorize: bool = True) -> pd.DataFrame:
    """prepare_X on the full pre-P frame with stats from train rows ("train") or train ∪ search ("train_search").

    ``winsorize=False`` only for models with ``winsorize_input = False`` (garch_t)."""
    # REQ: SPEC-§1.2-06, PAPER-§2.2-04 (stats from the fitting rows only); SPEC-§8.2-01 (garch_t unclipped)
    key = (ctx.token, fold.fold_id, kind, bool(winsorize), len(fold.search))
    if key not in _X_CACHE:
        while len(_X_CACHE) >= 2:
            _X_CACHE.pop(next(iter(_X_CACHE)))
        pos = _pos(ctx, fold.train) if kind == "train" else np.concatenate([_pos(ctx, fold.train),
                                                                           _pos(ctx, fold.search)])
        _X_CACHE[key] = prepare_X(ctx.frame, train_index=ctx.frame.index[pos], feature_columns=ctx.feature_columns,
                                  winsorize=winsorize)
    return _X_CACHE[key]


def _pos(ctx: RunContext, seg: pd.DatetimeIndex) -> np.ndarray:
    pos = ctx.dates.get_indexer(seg)
    if (pos < 0).any() or (len(pos) > 1 and not np.all(np.diff(pos) == 1)):
        raise ValueError("fold segment is not a contiguous run of the frame's dates")
    return pos


def _dist_rows(dist: Dist, rel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    loc = np.asarray(dist.loc, dtype=float)
    scale = np.broadcast_to(np.asarray(dist.scale, dtype=float), loc.shape)
    df = None if dist.df is None else np.broadcast_to(np.asarray(dist.df, dtype=float), loc.shape)
    return loc[rel], scale[rel], (None if df is None else df[rel])


def _labels(ctx: RunContext, h: int, ok: np.ndarray) -> pd.Series:
    y = ctx.frame[f"y_h{h}"].to_numpy(dtype=float)
    return pd.Series(np.where(ok, y, np.nan), index=ctx.frame.index, name=f"y_h{h}")


# ---------------------------------------------------------------- deep models (batch 2)

_DEEP_CACHE: dict = {}


def _deep_fit(ctx: RunContext, model: str, ci: int, fold: Fold, phase: str) -> dict:
    """One joint fit for all horizons, cached so the per-horizon units share it (in-process runs only).

    "search": fit on train rows, early stopping on the search segment, forecasts for train ∪ search rows.
    "refit": fit on train ∪ search for the step count found by "search", forecasts up to the confirm end.
    Labels are masked per horizon with the same masks as batch 1. ``new_seconds`` is non-zero only on the call
    that trained the network, so the run's timing counts each fit once.
    """
    # REQ: SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-03, SPEC-§1.2-02
    from src.tchin.models.baselines import deep

    key = (ctx.token, model, ci, fold.fold_id, phase, *([fold.confirm[0]] if phase == "refit" else []))
    if key in _DEEP_CACHE:
        return {**_DEEP_CACHE[key], "new_seconds": 0.0}
    t0 = time.perf_counter()
    params = ctx.grids[model][ci]
    train_kw = {k: params[k] for k in deep.TRAIN_KEYS if k in params}
    arch = {k: v for k, v in params.items() if k not in deep.TRAIN_KEYS}
    tr, se, cf = _pos(ctx, fold.train), _pos(ctx, fold.search), _pos(ctx, fold.confirm)
    a, c, e = int(tr[0]), int(se[-1]) + 1, int(cf[-1]) + 1
    refit = phase == "refit"
    X = _prepared(ctx, fold, "train_search" if refit else "train").to_numpy(dtype=np.float32)
    fit_y, val_y = [], []
    for h in ctx.horizons:
        y = ctx.frame[f"y_h{h}"].to_numpy(dtype=float)
        masks = segment_masks(fold, ctx.dates, h, ctx.cfg)
        fit_y.append(np.where(refit_mask(ctx, fold, h) if refit else masks["train"], y, np.nan)[a:c])
        val_y.append(np.where(masks["search"], y, np.nan)[a:c])
    if refit:
        first = _DEEP_CACHE[(ctx.token, model, ci, fold.fold_id, "search")]
        train_kw["max_steps"] = first["best_step"]
    fit = deep.fit_network(model, X[a:c], np.column_stack(fit_y), None if refit else np.column_stack(val_y),
                           target=ctx.feature_columns.index(TARGET_RET), lookback=ctx.lookback, arch=arch,
                           **train_kw)
    loc = deep.forecast_block(fit, X[a : e if refit else c], ctx.lookback)
    out = {"loc": loc, "best_step": fit.best_step,
           "converged": first["converged"] if refit else fit.stopped_early}
    _DEEP_CACHE[key] = out
    return {**out, "new_seconds": time.perf_counter() - t0}


def _tchin_fit(ctx: RunContext, model: str, ci: int, fold: Fold, phase: str) -> dict:
    """T-CHIN counterpart of ``_deep_fit``: same rows, masks, phases and cache; the forecast is a full Student-t."""
    # REQ: SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-03, SPEC-§1.2-06, SPEC-§3.2-01
    from src.tchin.model.temporal_basis import load_layout
    from src.tchin.models.baselines.deep import resolve_device
    from src.tchin.train.fit import fit_tchin

    key = (ctx.token, model, ci, fold.fold_id, phase, *([fold.confirm[0]] if phase == "refit" else []))
    if key in _DEEP_CACHE:
        return {**_DEEP_CACHE[key], "new_seconds": 0.0}
    t0 = time.perf_counter()
    params = dict(ctx.grids[model][ci])
    base_name = params.pop("base", None)
    tr, se, cf = _pos(ctx, fold.train), _pos(ctx, fold.search), _pos(ctx, fold.confirm)
    a, b, c, e = int(tr[0]), int(tr[-1]) + 1, int(se[-1]) + 1, int(cf[-1]) + 1
    refit = phase == "refit"
    end, basis_end = (e, c) if refit else (c, b)
    if "panel_n" in params:
        out = _panel_fit(ctx, fold, params, refit, basis_end, end,
                         _DEEP_CACHE[(ctx.token, model, ci, fold.fold_id, "search")] if refit else None)
        _DEEP_CACHE[key] = out
        return {**out, "new_seconds": time.perf_counter() - t0}
    X = _prepared(ctx, fold, "train_search" if refit else "train").to_numpy(dtype=np.float32)[a:end]
    missing = ctx.frame[ctx.feature_columns].isna().to_numpy()[a:end]
    fit_y, val_y = [], []
    for h in ctx.horizons:
        y = ctx.frame[f"y_h{h}"].to_numpy(dtype=float)
        masks = segment_masks(fold, ctx.dates, h, ctx.cfg)
        fit_y.append(np.where(refit_mask(ctx, fold, h) if refit else masks["train"], y, np.nan)[a:end])
        val_y.append(np.where(masks["search"], y, np.nan)[a:end])
    if refit:
        first = _DEEP_CACHE[(ctx.token, model, ci, fold.fold_id, "search")]
    fit_y, val_y = np.column_stack(fit_y), np.column_stack(val_y)
    base = None
    if base_name:
        base_ci = first["base_config"] if refit else _choose_base(ctx, base_name, val_y, a, end)
        base = _base_block(ctx, base_name, base_ci, a, end)
        fit_y = np.where(np.isfinite(base[0]), fit_y, np.nan)  # cold start: no base forecast, no training row
    fit = fit_tchin(X, missing, np.arange(basis_end - a), fit_y, None if refit else val_y,
                    load_layout(ctx.feature_columns), params, resolve_device(),
                    first["best_step"] if refit else None, base)
    loc, scale, df = fit.forecast()
    out = {"best_step": fit.best_step, "converged": first["converged"] if refit else fit.stopped_early}
    if base:
        # REQ: SPEC-§7-11 — lambda from the search segment only; the refit reuses it
        ok = np.isfinite(val_y)
        out["base_config"] = base_ci
        out["lam"] = first["lam"] if refit else [
            hy.choose_lambda(*(m[ok[:, k], k] for m in (val_y, base[0], loc, base[1], base[2])))
            for k in range(len(ctx.horizons))]
        out["shift"] = _shift_checks(base, fit_y, val_y if not refit else None, basis_end - a)
        loc, scale, df = hy.corrected(base[0], loc, out["lam"]), base[1], base[2]
    out.update(loc=loc, scale=scale, df=df)
    _DEEP_CACHE[key] = out
    return {**out, "new_seconds": time.perf_counter() - t0}


def _panel_fit(ctx: RunContext, fold: Fold, params: dict, refit: bool, basis_end: int, end: int,
               first: dict | None) -> dict:
    """Many-stock fit; returns the target's forecasts like ``_tchin_fit`` plus every stock's confirm forecasts."""
    # REQ: SPEC-§7-01, SPEC-§7-04, SPEC-§7-05, SPEC-§8.1-02, SPEC-§8.1-03
    from src.tchin.model.temporal_basis import load_layout
    from src.tchin.models.baselines.deep import resolve_device
    from src.tchin.train.fit_panel import fit_panel

    own = own_columns(ctx.feature_columns)
    market = [c for c in ctx.feature_columns if c not in set(own)]
    p_start = pd.Timestamp(ctx.cfg.p_start)
    fit_mask, val_mask = [], []
    for h in ctx.horizons:  # calendar masks only: the same days for every stock
        masks = segment_masks(fold, ctx.dates, h, ctx.cfg)
        in_seg = np.asarray(ctx.dates.isin(fold.train) | ctx.dates.isin(fold.search))
        fit_mask.append(in_seg & label_mask(ctx.dates, h, fold.confirm[0]) & label_mask(ctx.dates, h, p_start)
                        if refit else masks["train"])
        val_mask.append(masks["search"])
    fit = fit_panel(ctx.panel, _prepared(ctx, fold, "train_search" if refit else "train")[market].to_numpy(np.float32),
                    ctx.frame[market].isna().to_numpy(), load_layout(own + market), np.column_stack(fit_mask),
                    None if refit else np.column_stack(val_mask), basis_end, end, params, resolve_device(),
                    first["best_step"] if refit else None)
    s = ctx.panel
    stock, day = s.stock[fit.row], s.day[fit.row]
    mine = np.flatnonzero(stock == s.target)
    loc, scale = (np.full((end, len(ctx.horizons)), np.nan) for _ in range(2))
    loc[day[mine]], scale[day[mine]], df = fit.forecast(mine)
    out = {"loc": loc, "scale": scale, "df": df, "best_step": fit.best_step,
           "converged": first["converged"] if refit else fit.stopped_early}
    if refit:
        at = np.flatnonzero(day >= basis_end)
        o_loc, o_scale, _ = fit.forecast(at)
        out["others"] = {"stock": stock[at], "day": day[at], "loc": o_loc, "scale": o_scale, "y": s.y[fit.row[at]],
                         "trained": fit.asset.cpu().numpy()[at] >= 0, "bench_loc": fit.y_mean[at],
                         "bench_scale": fit.y_std[at] * fit.start[0], "bench_df": fit.start[1]}
    return out


def _panel_rows(ctx: RunContext, name: str, h: int, fold: Fold, d: dict, confirm: np.ndarray) -> pd.DataFrame:
    """Every forecast of the confirm days. ``y`` is NaN when no label was observed (a halt or a delisting ahead):
    such rows must stay, since leaving them out of a stock choice would use the future."""
    # REQ: SPEC-§1.2-02, SPEC-§1.2-07
    o, k = d["others"], ctx.horizons.index(h)
    keep = confirm[o["day"]]
    stock = o["stock"][keep]
    group = np.select([stock == ctx.panel.target, ctx.panel.holdout[stock], o["trained"][keep]],
                      ["target", "holdout", "trained"], "new")
    return pd.DataFrame({"model": name, "horizon": h, "fold": fold.fold_id, "date": ctx.dates[o["day"][keep]],
                         "symbol": np.array(ctx.panel.symbols)[stock], "group": group, "y": o["y"][keep, k],
                         "loc": o["loc"][keep, k], "scale": o["scale"][keep, k], "df": d["df"][k],
                         "bench_loc": o["bench_loc"][keep, k], "bench_scale": o["bench_scale"][keep, k],
                         "bench_df": o["bench_df"][k]})


def panel_metrics(rows: pd.DataFrame) -> pd.DataFrame:
    """Per model, horizon and group: against each stock's own unconditional Student-t (its past labels only).

    The bootstrap resamples blocks of days of the cross-sectional mean, so stocks of one day stay together.
    """
    # REQ: SPEC-§7-05 (single vs panel, unseen-stock holdout), SPEC-§8.1-05, SPEC-§8.1-09
    out = []
    rows = rows[np.isfinite(rows["y"])]
    for (m, h, g), r in rows.groupby(["model", "horizon", "group"], sort=True):
        y = r["y"].to_numpy()
        a = _row_nll(y, Dist("t", r["loc"].to_numpy(), r["scale"].to_numpy(), r["df"].to_numpy()))
        b = _row_nll(y, Dist("t", r["bench_loc"].to_numpy(), r["bench_scale"].to_numpy(), r["bench_df"].to_numpy()))
        daily = pd.Series(a - b).groupby(r["date"].to_numpy()).mean().sort_index().to_numpy()
        lo, hi = block_bootstrap_ci(daily, max(5, int(h)), n_boot=N_BOOT, seed=BOOT_SEED)
        moved = y != 0
        out.append({"model": m, "horizon": h, "group": g, "n": len(r), "n_stocks": r["symbol"].nunique(),
                    "n_days": len(daily), "nll": a.mean(), "nll_bench": b.mean(), "nll_diff": daily.mean(),
                    "nll_diff_lo": lo, "nll_diff_hi": hi,
                    "r2_oos": 1 - ((y - r["loc"]) ** 2).sum() / ((y - r["bench_loc"]) ** 2).sum(),
                    "direction_acc": ((r["loc"] > 0) == (y > 0))[moved].mean(), "up_share": (y > 0)[moved].mean()})
    return pd.DataFrame(out)


def _tchin_dist(d: dict, k: int) -> Dist:
    loc, df = d["loc"][:, k], d["df"]
    return Dist("t", loc=loc, scale=d["scale"][:, k], df=df[:, k] if df.ndim == 2 else np.full(len(loc), df[k]))


# ---------------------------------------------------------------- hybrid (base forecast + T-CHIN correction)


def _base_table(ctx: RunContext, name: str) -> hy.BaseForecasts:
    """Every config's out-of-fold base forecasts, computed once per run. The base must be a model of the run."""
    key = (ctx.token, "base", name)
    if key not in _DEEP_CACHE:
        if ctx.refit_days:
            raise ValueError("hybrid models have one refit per fold; refit_days is not supported")
        if name not in ctx.grids:
            raise ValueError(f"hybrid base {name!r} must be one of the run's models")
        own = [int(_pos(ctx, seg)[0]) for f in ctx.folds for seg in (f.search, f.confirm)]
        _DEEP_CACHE[key] = hy.base_forecasts(ctx.frame, ctx.dates, ctx.feature_columns, name, ctx.grids[name],
                                             ctx.horizons, hy.block_starts(own, ctx.cfg.step_days), len(ctx.frame))
    return _DEEP_CACHE[key]


def _base_block(ctx: RunContext, name: str, configs: list[int], a: int, end: int) -> tuple[np.ndarray, ...]:
    t = _base_table(ctx, name)
    return tuple(np.column_stack([m[c, a:end, k] for k, c in enumerate(configs)]) for m in (t.loc, t.scale, t.df))


def _choose_base(ctx: RunContext, name: str, val_y: np.ndarray, a: int, end: int) -> list[int]:
    """The base config per horizon, by the same rule as the base on its own: search NLL, converged fits first."""
    # REQ: SPEC-§8.1-01, SPEC-§4.1-06
    t, out = _base_table(ctx, name), []
    for k in range(len(ctx.horizons)):
        ok = np.isfinite(val_y[:, k])
        rows = [[m[c, a:end, k][ok] for m in (t.loc, t.scale, t.df, t.converged)] for c in range(len(t.loc))]
        out.append(select_config([nll(val_y[ok, k], Dist("t", *r[:3])) for r in rows], [r[3].all() for r in rows])[0])
    return out


def _shift_checks(base: tuple, fit_y: np.ndarray, val_y: np.ndarray | None, n_fit: int) -> dict:
    """Base forecasts on training rows vs the rows it serves next. Confirm labels are never used here."""
    # REQ: SPEC-§7-11, PAPER-§7.1-05
    loc, scale, df = base

    def mean_nll(y):
        return [nll(y[ok, k], Dist("t", loc[ok, k], scale[ok, k], df[ok, k]))
                for k, ok in enumerate(np.isfinite(y).T)]

    return {"cold_start_rows": int(np.isnan(loc[:n_fit, 0]).sum()),
            "train_rows": np.isfinite(fit_y).sum(0).tolist(),
            "base_nll_train": mean_nll(fit_y),
            "base_nll_search": mean_nll(val_y) if val_y is not None else None,
            "base_scale_train": np.nanmedian(scale[:n_fit], axis=0).tolist(),
            "base_scale_served": np.nanmedian(scale[n_fit:], axis=0).tolist()}


def phase_a_unit(ctx: RunContext, unit: tuple[str, int, int]) -> list[dict]:
    """Selection fits of one (model, config, horizon) across all folds: fit on train, score on search."""
    # REQ: SPEC-§8.1-01, PAPER-§7.2-02
    model_name, ci, h = unit
    is_deep = model_name in DEEP_MODELS
    params = ctx.grids[model_name][ci]
    y = ctx.frame[f"y_h{h}"].to_numpy(dtype=float)
    out = []
    for fold in ctx.folds:
        tr, se = _pos(ctx, fold.train), _pos(ctx, fold.search)
        a, b, c = int(tr[0]), int(tr[-1]) + 1, int(se[-1]) + 1
        masks = segment_masks(fold, ctx.dates, h, ctx.cfg)
        fit_ok = masks["train"] & np.isfinite(y)
        if is_tchin(model_name):
            d = _tchin_fit(ctx, model_name, ci, fold, "search")
            k = ctx.horizons.index(h)
            dist = _tchin_dist(d, k)
            dist_source, converged, n_iter, seconds = "native", d["converged"][k], d["best_step"][k], d["new_seconds"]
        elif is_deep:
            d = _deep_fit(ctx, model_name, ci, fold, "search")
            loc_all = d["loc"][:, ctx.horizons.index(h)]
            dist = Dist("t", loc=loc_all, scale=np.ones(len(loc_all)), df=np.full(len(loc_all), 5.0))  # loc only
            dist_source, converged, n_iter, seconds = "residual_t", d["converged"], d["best_step"], d["new_seconds"]
        else:
            model = build_baseline(model_name, _params(model_name, params, h, ctx.lags, ctx.seeds.get(model_name)))
            X = _prepared(ctx, fold, "train", getattr(model, "winsorize_input", True))
            t0 = time.perf_counter()
            model.fit(slice_block(X, a, b), _labels(ctx, h, fit_ok).iloc[a:b])
            dist = model.predict(slice_block(X, a, c))
            seconds = time.perf_counter() - t0
            dist_source, converged, n_iter = model.dist_source, model.converged_, model.n_iter_
        score_pos = np.flatnonzero(masks["search"] & np.isfinite(y))
        if score_pos.size == 0 or score_pos.min() < int(se[0]) or score_pos.max() >= c:
            raise RuntimeError(f"search scoring rows outside the search segment (fold {fold.fold_id})")
        loc, scale, df = _dist_rows(dist, score_pos - a)
        ys = y[score_pos]
        finite = np.isfinite(loc) & np.isfinite(scale)
        n_bad = int((~finite).sum())
        if dist_source == "residual_t":
            score = float(np.mean((ys - loc) ** 2)) if n_bad == 0 else float("inf")
        else:
            score = nll(ys, Dist(dist.family, loc, scale, df)) if n_bad == 0 else float("inf")
        out.append({
            "fold": fold.fold_id, "score": score, "n_nonfinite": n_bad,
            "score_pos": score_pos.tolist(), "residuals": (ys - loc).tolist(),
            "fit_block": (a, b), "predict_block": (a, c),
            "converged": bool(converged), "n_iter": int(n_iter), "seconds": seconds,
        })
    return out


def choose_config(scores: Sequence[float]) -> int:
    """Index of the smallest score; NaN counts as +inf; ties go to the earliest config."""
    best, best_i = float("inf"), -1
    for i, s in enumerate(scores):
        s = float(s)
        if np.isnan(s):
            s = float("inf")
        if s < best:
            best, best_i = s, i
    if best_i < 0:
        raise ValueError("no config produced a finite search score")
    return best_i


def select_config(scores: Sequence[float], converged: Sequence[bool]) -> tuple[int, bool]:
    """(config index, all_unconverged): ``choose_config`` over the configs whose search fit converged.

    If no config converged, every config is a candidate and ``all_unconverged`` is True. If configs converged
    but none of them has a finite score, ``choose_config`` raises (as it does when no config is finite).
    """
    conv = [bool(c) for c in converged]
    if len(conv) != len(scores):
        raise ValueError("scores and converged flags differ in length")
    if not any(conv):
        return choose_config(scores), True
    return choose_config([float(s) if c else float("inf") for s, c in zip(scores, conv, strict=True)]), False


def refit_mask(ctx: RunContext, fold: Fold, h: int) -> np.ndarray:
    """Refit samples: train ∪ search rows whose label ends before confirm start and before p_start, finite y.

    Train labels ending inside the search segment are included: they end before confirm start, so the
    confirm forecasts never see them (controller correction to ruling R2.3).
    """
    # REQ: SPEC-§8.1-02, SPEC-§8.1-03, PAPER-§7.2-03
    y = ctx.frame[f"y_h{h}"].to_numpy(dtype=float)
    in_seg = np.asarray(ctx.dates.isin(fold.train) | ctx.dates.isin(fold.search))
    return (in_seg & label_mask(ctx.dates, h, fold.confirm[0])
            & label_mask(ctx.dates, h, pd.Timestamp(ctx.cfg.p_start)) & np.isfinite(y))


def phase_b_unit(ctx: RunContext, unit: tuple[str, int, int],
                 chosen: list[tuple[int, list[float]]]) -> tuple[list[dict], list[float]]:
    """Refit the chosen config per fold on train ∪ search and predict the confirm segment.

    With a refit schedule (unit[2] = days > 0) this is done for each piece of the confirm segment in turn.

    Returns (prediction rows, fit+predict wall seconds per fold)."""
    # REQ: SPEC-§8.1-01 (only confirm rows are reported), SPEC-§8.1-02, SPEC-§8.1-03
    model_name, h, days = unit
    y = ctx.frame[f"y_h{h}"].to_numpy(dtype=float)
    rows, seconds = [], []
    pieces = [(sub, ci, resid) for fold, (ci, resid) in zip(ctx.folds, chosen, strict=True)
              for sub in sub_folds(fold, days)]
    for fold, ci, resid in pieces:
        params = ctx.grids[model_name][ci]
        tr, se, cf = _pos(ctx, fold.train), _pos(ctx, fold.search), _pos(ctx, fold.confirm)
        a, c, e = int(tr[0]), int(se[-1]) + 1, int(cf[-1]) + 1
        masks = segment_masks(fold, ctx.dates, h, ctx.cfg)
        if is_tchin(model_name):
            d = _tchin_fit(ctx, model_name, ci, fold, "refit")
            dist = _tchin_dist(d, ctx.horizons.index(h))
            if "others" in d:
                ctx.panel_rows.append(_panel_rows(ctx, refit_name(model_name, days), h, fold, d, masks["confirm"]))
            dist_source, residual_source, seed_points = "native", "native", None
            k = ctx.horizons.index(h)
            converged, n_iter = d["converged"][k], d["best_step"][k]
            if "lam" in d:
                s = {**_DEEP_CACHE[(ctx.token, model_name, ci, fold.fold_id, "search")]["shift"], **{
                    f"refit_{n}": v for n, v in d["shift"].items() if n != "base_nll_search"}}
                ctx.hybrid_rows.append({"model": model_name, "horizon": h, "fold": fold.fold_id, "config_index": ci,
                                        "base": params["base"], "base_config": d["base_config"][k],
                                        "lambda": d["lam"][k], "best_step": n_iter,
                                        **{n: v[k] if isinstance(v, list) else v for n, v in s.items()}})
            seconds.append(d["new_seconds"])
        elif model_name in DEEP_MODELS:
            d = _deep_fit(ctx, model_name, ci, fold, "refit")
            loc_all = d["loc"][:, ctx.horizons.index(h)]
            s, nu = fit_residual_t(np.asarray(resid, dtype=float))  # train-only fit's search residuals
            dist = Dist("t", loc=loc_all, scale=np.full(len(loc_all), s), df=np.full(len(loc_all), nu))
            dist_source, residual_source, seed_points = "residual_t", "external", None
            converged, n_iter = d["converged"], d["best_step"]
            seconds.append(d["new_seconds"])
        else:
            fit_ok = refit_mask(ctx, fold, h)
            model = build_baseline(model_name, _params(model_name, params, h, ctx.lags, ctx.seeds.get(model_name)))
            X = _prepared(ctx, fold, "train_search", getattr(model, "winsorize_input", True))
            t0 = time.perf_counter()
            model.fit(slice_block(X, a, c), _labels(ctx, h, fit_ok).iloc[a:c])
            if model.dist_source == "residual_t":
                model.set_residuals(np.asarray(resid, dtype=float))  # after the final refit (Task 8 contract)
                if model.residual_source_ != "external":
                    raise RuntimeError("residual-t distribution is not fit on external search residuals")
                residual_source = model.residual_source_
            else:
                residual_source = "native"
            block = slice_block(X, a, e)
            dist = model.predict(block)
            seed_points = model.predict_seed_points(block) if hasattr(model, "predict_seed_points") else None
            seconds.append(time.perf_counter() - t0)
            dist_source, converged, n_iter = model.dist_source, model.converged_, model.n_iter_
        keep = np.flatnonzero(masks["confirm"] & np.isfinite(y))
        if keep.size == 0 and days:  # the last pieces before P have no label for the long horizons
            continue
        if keep.size == 0 or keep.min() < int(cf[0]) or keep.max() >= e:
            raise RuntimeError(f"confirm rows outside the confirm segment (fold {fold.fold_id})")
        loc, scale, df = _dist_rows(dist, keep - a)
        if not (np.isfinite(loc).all() and np.isfinite(scale).all()):
            raise RuntimeError(f"non-finite confirm forecast: {model_name} h={h} fold={fold.fold_id}")
        chosen_json = json.dumps(params, sort_keys=True)
        # REQ: SPEC-§8.2-11 — per-seed point forecasts; NaN for single-seed / deterministic models
        seed_loc = np.full((len(ctx.seed_columns), keep.size), np.nan)
        if seed_points is not None:
            if seed_points.shape[0] > len(ctx.seed_columns):
                raise RuntimeError(f"{model_name} has more seeds than loc_seed columns")
            seed_loc[: seed_points.shape[0]] = seed_points[:, keep - a]
            if not np.allclose(seed_loc[: seed_points.shape[0]].mean(axis=0), loc, rtol=1e-12, atol=1e-15):
                raise RuntimeError(f"{model_name}: loc is not the mean of the seed forecasts")
        for j, p in enumerate(keep):
            rows.append({
                "model": refit_name(model_name, days), "horizon": int(h), "fold": int(fold.fold_id), "date": ctx.dates[p],
                "y": float(y[p]), "loc": float(loc[j]), "scale": float(scale[j]),
                "df": float("nan") if df is None else float(df[j]), "family": dist.family,
                "dist_source": dist_source, "residual_source": residual_source,
                "chosen_params": chosen_json, "config_index": int(ci),
                "converged": bool(converged), "n_iter": int(n_iter),
                **{col: float(seed_loc[k, j]) for k, col in enumerate(ctx.seed_columns)},
            })
    return rows, [sum(s for (sub, _, _), s in zip(pieces, seconds, strict=True) if sub.fold_id == f.fold_id)
                  for f in ctx.folds]


# ---------------------------------------------------------------- execution (serial or process pool)

_CTX: RunContext | None = None
_LIMITS = None


def _init_worker(ctx: RunContext) -> None:
    global _CTX, _LIMITS
    for v in THREAD_VARS:
        os.environ[v] = "1"
    from threadpoolctl import threadpool_limits

    _LIMITS = threadpool_limits(limits=1)
    _CTX = ctx


def _recorded(fn: Callable, ctx, *args):
    """Run ``fn(ctx, *args)`` and return (result, [(category name, message), ...]) of every warning raised."""
    # REQ: SPEC-§9-06 — warnings are collected inside the worker and reported in the manifest
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn(ctx, *args)
    return result, [(w.category.__name__, str(w.message)) for w in caught]


def summarize_warnings(caught: Sequence[tuple[str, str]]) -> dict:
    """{"total": n, "by_category": {category: {"count": n, "first_messages": first 5 unique messages}}}."""
    by_cat: dict[str, dict] = {}
    for cat, msg in caught:
        rec = by_cat.setdefault(cat, {"count": 0, "first_messages": []})
        rec["count"] += 1
        if msg not in rec["first_messages"] and len(rec["first_messages"]) < N_WARNING_MESSAGES:
            rec["first_messages"].append(msg)
    return {"total": int(len(caught)), "by_category": dict(sorted(by_cat.items()))}


def _worker_call(fn_name: str, args: tuple):
    return _recorded(globals()[fn_name], _CTX, *args)


def _log_progress(fn: Callable, i: int, n: int, task: tuple) -> None:
    log.info("%s %d/%d done: %s", fn.__name__, i, n, task[0])


@contextmanager
def _single_thread_env():
    saved = {v: os.environ.get(v) for v in THREAD_VARS}
    for v in THREAD_VARS:
        os.environ[v] = "1"  # inherited by spawned workers before they import numerical libraries
    try:
        yield
    finally:
        for v, old in saved.items():
            if old is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = old


@contextmanager
def _executor(ctx: RunContext, n_jobs: int):
    """Yields run(fn, list_of_args) -> [(result, warnings)] in submission order. n_jobs == 1 runs in-process."""
    from threadpoolctl import threadpool_limits

    if n_jobs <= 1:
        with threadpool_limits(limits=1):
            def run_serial(fn: Callable, tasks: list[tuple]):
                out = []
                for i, t in enumerate(tasks, 1):
                    out.append(_recorded(fn, ctx, *t))
                    _log_progress(fn, i, len(tasks), t)
                return out

            yield run_serial
        return
    with _single_thread_env(), ProcessPoolExecutor(max_workers=n_jobs, initializer=_init_worker,
                                                   initargs=(ctx,)) as ex:
        def run(fn: Callable, tasks: list[tuple]):
            futures = [ex.submit(_worker_call, fn.__name__, t) for t in tasks]
            out = []
            for i, (f, t) in enumerate(zip(futures, tasks, strict=True), 1):
                out.append(f.result())
                _log_progress(fn, i, len(tasks), t)
            return out

        yield run


def execute(ctx: RunContext, n_jobs: int) -> tuple[pd.DataFrame, dict]:
    """Phase A (selection) and phase B (refit + confirm); returns sorted predictions and selection records."""
    units_a = [(m, ci, h) for m in ctx.models for ci in range(len(ctx.grids[m])) for h in ctx.horizons]
    n_folds = len(ctx.folds)
    timing = {m: {"total_seconds": 0.0, "per_fold_seconds": [0.0] * n_folds, "selection_seconds": 0.0,
                  "refit_confirm_seconds": 0.0} for m in ctx.models}
    caught: list[tuple[str, str]] = []
    with _executor(ctx, n_jobs) as run:
        out_a = run(phase_a_unit, [(u,) for u in units_a])
        caught += [w for _, ws in out_a for w in ws]
        res_a = dict(zip(units_a, [r for r, _ in out_a], strict=True))
        for (m, _ci, _h), per_fold in res_a.items():
            for k, r in enumerate(per_fold):
                timing[m]["per_fold_seconds"][k] += r["seconds"]
                timing[m]["selection_seconds"] += r["seconds"]
        log.info("selection fits done for %d units", len(units_a))
        units_b, chosen_all, selection = [], [], []
        unconverged = {m: {"selection_fits": 0, "selection_total": 0, "refit_fits": 0, "refit_total": 0}
                       for m in ctx.models}
        for (m, _ci, _h), per_fold in res_a.items():
            unconverged[m]["selection_total"] += len(per_fold)
            unconverged[m]["selection_fits"] += sum(not r["converged"] for r in per_fold)
        for m in ctx.models:
            for h in ctx.horizons:
                chosen = []
                for k, fold in enumerate(ctx.folds):
                    recs = [res_a[(m, j, h)][k] for j in range(len(ctx.grids[m]))]
                    scores = [r["score"] for r in recs]
                    conv = [r["converged"] for r in recs]
                    ci, all_unconv = select_config(scores, conv)  # per fold, this fold's search segment only
                    chosen.append((ci, res_a[(m, ci, h)][k]["residuals"]))
                    if all_unconv:
                        log.warning("all configs unconverged: model=%s h=%s fold=%s", m, h, fold.fold_id)
                    selection.append({
                        "model": m, "horizon": int(h), "fold": fold.fold_id, "config_index": ci,
                        "all_unconverged": bool(all_unconv),
                        "search_scores": [{"config_index": j,
                                           "score": float(r["score"]) if np.isfinite(r["score"]) else None,
                                           "converged": bool(r["converged"])} for j, r in enumerate(recs)],
                        "n_nonfinite_search": [r["n_nonfinite"] for r in recs]})
                for days in (0, *ctx.refit_days):
                    units_b.append((m, h, days))
                    chosen_all.append(chosen)
        out_b = run(phase_b_unit, [(u, ch) for u, ch in zip(units_b, chosen_all, strict=True)])
        caught += [w for _, ws in out_b for w in ws]
        log.info("refit + confirm done for %d units", len(units_b))
    for (m, _h, _days), ((_rows, secs), _ws) in zip(units_b, out_b, strict=True):
        for k, sec in enumerate(secs):
            timing[m]["per_fold_seconds"][k] += sec
            timing[m]["refit_confirm_seconds"] += sec
    for t in timing.values():
        t["total_seconds"] = float(sum(t["per_fold_seconds"]))
    rows = [r for ((unit_rows, _secs), _ws) in out_b for r in unit_rows]
    pred = pd.DataFrame(rows)
    base = {refit_name(m, d): m for m in ctx.models for d in (0, *ctx.refit_days)}
    for (name, _h, _f), grp in pred.groupby(["model", "horizon", "fold"], sort=False):
        m = base[name]
        unconverged[m]["refit_total"] += 1
        unconverged[m]["refit_fits"] += int(not grp["converged"].iloc[0])
    pred = pred.sort_values(["model", "horizon", "fold", "date"], kind="mergesort").reset_index(drop=True)
    assert_pre_p(pd.DatetimeIndex(pred["date"]), ctx.cfg)
    return pred, {"selection": selection, "unconverged": unconverged, "timing": timing,
                  "warnings": summarize_warnings(caught)}


# ---------------------------------------------------------------- metrics


def _dist(g: pd.DataFrame) -> Dist:
    family = g["family"].iloc[0]
    return Dist(family, g["loc"].to_numpy(), g["scale"].to_numpy(),
                g["df"].to_numpy() if family == "t" else None)


def _row_nll(y: np.ndarray, d: Dist) -> np.ndarray:
    z = (y - d.loc) / d.scale
    lp = stats.norm.logpdf(z) if d.df is None else stats.t.logpdf(z, d.df)
    return -(lp - np.log(d.scale))


def _point_metrics(y, loc, bench, suffix: str = "") -> dict:
    return {
        f"r2_oos{suffix}": fc.r2_oos(y, loc, bench),
        f"mae{suffix}": fc.mae(y, loc),
        f"rmse{suffix}": fc.rmse(y, loc),
        f"directional_accuracy{suffix}": fc.directional_accuracy(y, loc),
        f"mcc{suffix}": fc.mcc(y, loc),
        f"direction_excluded{suffix}": fc.direction_excluded_count(y, loc),
    }


def _differential_cols(name: str, d: np.ndarray, h: int) -> dict:
    # REQ: SPEC-§8.1-06, SPEC-§8.1-07, SPEC-§8.1-08, PAPER-§7.2-04
    L = max(5, int(h))
    lo, hi = block_bootstrap_ci(d, block_len=L, n_boot=N_BOOT, seed=BOOT_SEED)
    hac = hac_mean_test(d, h=int(h))
    out = {f"{name}_mean": float(np.mean(d)), f"{name}_ci_lo": lo, f"{name}_ci_hi": hi,
           f"{name}_block_len": L, f"{name}_hac_se": hac["hac_se"], f"{name}_hac_t": hac["t_stat"],
           f"{name}_hac_p": hac["p_value"], f"{name}_hac_lag": hac["lag"]}
    for bl, (slo, shi) in block_len_sensitivity(d, SENSITIVITY_LENS, n_boot=N_BOOT, seed=BOOT_SEED).items():
        out[f"{name}_ci_lo_b{bl}"] = slo
        out[f"{name}_ci_hi_b{bl}"] = shi
    return out


def compute_metrics(pred: pd.DataFrame, ctx: RunContext) -> pd.DataFrame:
    """One row per model × horizon, pooled over the folds' confirm rows in date order (ruling R4)."""
    # REQ: SPEC-§8.1-09, PAPER-§7.2-05, SPEC-§8.1-10 (per horizon only; nothing is averaged across horizons)
    confirm_grid = pd.DatetimeIndex(sorted(set().union(*[set(f.confirm) for f in ctx.folds])))
    key = ["fold", "date"]
    out = []
    for h in ctx.horizons:
        bench = pred[(pred["model"] == BENCHMARK) & (pred["horizon"] == h)].sort_values("date", kind="mergesort")
        if not bench["date"].is_unique:
            raise RuntimeError("pooled confirm dates repeat; folds' confirm segments must not overlap")
        sub = set(non_overlapping_subsample(confirm_grid, int(h)))  # every h-th trading day of the confirm grid
        bdist = _dist(bench)
        yb = bench["y"].to_numpy()
        for m in ctx.report_models:
            g = pred[(pred["model"] == m) & (pred["horizon"] == h)].sort_values("date", kind="mergesort")
            # benchmark on the same fold, row and horizon (ruling R3)
            if not g[key].reset_index(drop=True).equals(bench[key].reset_index(drop=True)):
                raise RuntimeError(f"benchmark rows differ from {m} rows at h={h}")
            y, loc = g["y"].to_numpy(), g["loc"].to_numpy()
            if not np.array_equal(y, yb):
                raise RuntimeError(f"labels differ between {m} and the benchmark at h={h}")
            lb = bench["loc"].to_numpy()
            d = _dist(g)
            rn_m, rn_b = _row_nll(y, d), _row_nll(y, bdist)
            nll_m, nll_b = nll(y, d), nll(y, bdist)
            if not (np.isclose(rn_m.mean(), nll_m, rtol=1e-10, atol=1e-12)
                    and np.isclose(rn_b.mean(), nll_b, rtol=1e-10, atol=1e-12)):
                raise RuntimeError("per-row NLL disagrees with calibration.nll")
            cov = coverage(y, d, COVERAGE_LEVELS)
            ks = stats.kstest(pit(y, d), "uniform")
            row = {"model": m, "horizon": int(h), "n": int(len(g)), "n_folds": int(g["fold"].nunique()),
                   **_point_metrics(y, loc, lb),
                   "nll": nll_m, "nll_diff_vs_hist_mean": nll_m - nll_b, "crps": crps(y, d),
                   **{f"coverage_{int(round(lv * 100))}": cov[lv] for lv in COVERAGE_LEVELS},
                   "pit_ks_stat": float(ks.statistic), "pit_ks_pvalue": float(ks.pvalue),
                   "dist_source": g["dist_source"].iloc[0], "family": g["family"].iloc[0],
                   "n_unconverged_fits": int((~g.groupby("fold")["converged"].first()).sum())}
            row.update(_differential_cols("se_diff", (y - loc) ** 2 - (y - lb) ** 2, h))
            row.update(_differential_cols("nll_diff", rn_m - rn_b, h))
            row.update(fc.direction_metrics(y, loc, h, n_boot=N_BOOT, seed=BOOT_SEED))
            # auxiliary non-overlapping evaluation (SPEC-§8.1-08)
            sel = np.asarray(pd.DatetimeIndex(g["date"]).isin(sub))
            row["n_nonoverlap"] = int(sel.sum())
            row.update(_point_metrics(y[sel], loc[sel], lb[sel], suffix="_nonoverlap"))
            out.append(row)
    metrics = pd.DataFrame(out)
    return metrics.sort_values(["model", "horizon"], kind="mergesort").reset_index(drop=True)


def compare_refits(pred: pd.DataFrame, ctx: RunContext) -> pd.DataFrame:
    """Each extra refit schedule minus the same model refitted once per fold, on the same rows (negative = better)."""
    # REQ: SPEC-§8.1-06, SPEC-§8.1-07, SPEC-§8.1-08, SPEC-§8.1-10
    out = []
    for m in ctx.models:
        for h in ctx.horizons:
            side = {d: pred[(pred["model"] == refit_name(m, d)) & (pred["horizon"] == h)].sort_values("date")
                    for d in (0, *ctx.refit_days)}
            y = side[0]["y"].to_numpy()
            for d in ctx.refit_days:
                if not np.array_equal(side[d]["date"].to_numpy(), side[0]["date"].to_numpy()):
                    raise RuntimeError(f"refit schedules cover different rows: {m} h={h} days={d}")
                row = {"model": m, "refit_days": d, "horizon": int(h), "n": len(y)}
                sq = [(y - side[k]["loc"].to_numpy()) ** 2 for k in (d, 0)]
                ll = [_row_nll(y, _dist(side[k])) for k in (d, 0)]
                out.append({**row, **_differential_cols("se_diff", sq[0] - sq[1], h),
                            **_differential_cols("nll_diff", ll[0] - ll[1], h)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- summary (generated from metrics.csv only)

PRIMARY_COLS = ["dist_source", "n", "r2_oos", "se_diff_ci_lo", "se_diff_ci_hi", "se_diff_hac_p", "nll",
                "nll_diff_vs_hist_mean", "nll_diff_ci_lo", "nll_diff_ci_hi", "nll_diff_hac_p"]
AUX_COLS = ["mae", "rmse", "crps", "coverage_50", "coverage_80", "coverage_90", "coverage_95", "pit_ks_stat",
            "pit_ks_pvalue", "directional_accuracy", "mcc", "direction_excluded", "n_nonoverlap",
            "r2_oos_nonoverlap", "mae_nonoverlap", "rmse_nonoverlap", "n_unconverged_fits"]

DIRECTION_COLS = ["dir_n", "dir_hit_rate", "dir_always_up_rate", "dir_hit_edge", "dir_hit_edge_ci_lo",
                  "dir_hit_edge_ci_hi", "dir_hit_rate_when_up", "dir_hit_rate_when_down",
                  "dir_balanced_accuracy", "dir_called_up_rate", "dir_precision_up", "dir_precision_down"]


def fmt_number(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, str):
        return v
    v = float(v)
    return "nan" if np.isnan(v) else f"{v:.6g}"


def _table(metrics: pd.DataFrame, h: int, cols: list[str]) -> list[str]:
    sub = metrics[metrics["horizon"] == h]
    lines = ["| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for _, r in sub.iterrows():
        lines.append(f"| {r['model']} | " + " | ".join(fmt_number(r[c]) for c in cols) + " |")
    return lines


def render_summary(metrics_csv: Path, run_id: str, batch: int) -> str:
    metrics = pd.read_csv(metrics_csv)
    horizons = sorted(int(h) for h in metrics["horizon"].unique())
    lines = [f"# P0 batch {batch} summary: {run_id}", "",
             D_ONLY_TEXT, "",
             f"- Selection criterion: {SELECTION_CRITERION}",
             f"- Block-length rule: {BLOCK_LEN_RULE}",
             "- dist_source `residual_t` = 잔차 보정 분포 (Student-t fit to the train-only fit's out-of-sample "
             "search residuals); `native` = the model's own distribution.",
             "- R²_OOS and the NLL difference are relative to hist_mean on the same rows. Differentials are "
             "model loss minus hist_mean loss (negative = better than hist_mean).",
             "- Every number below is formatted by code from metrics.csv (6 significant digits).", "",
             "## Primary: R²_OOS and NLL vs hist_mean (h = 1, 60, 120)", ""]
    primary = [h for h in horizons if h in PRIMARY_HORIZONS]
    if not primary:
        lines += ["(no primary horizon in this run)", ""]
    for h in primary:
        lines += [f"### h={h}", "", *_table(metrics, h, PRIMARY_COLS), ""]
    lines += ["## Direction (binary up/down) vs always calling up", ""]
    for h in horizons:
        lines += [f"### h={h}", "", *_table(metrics, h, DIRECTION_COLS), ""]
    lines += ["## Auxiliary", ""]
    for h in horizons:
        lines += [f"### h={h}", ""]
        if h not in PRIMARY_HORIZONS:
            lines += [*_table(metrics, h, PRIMARY_COLS), ""]
        lines += [*_table(metrics, h, AUX_COLS), ""]
    return "\n".join(lines)


def parse_summary_tables(text: str) -> list[dict]:
    """Tables of a summary.md: [{"horizon", "columns", "rows": [{"model", "values": {col: cell}}]}]."""
    tables, horizon, cur = [], None, None
    for line in text.splitlines():
        if line.startswith("### h="):
            horizon, cur = int(line[len("### h="):].strip()), None
            continue
        if not line.startswith("|"):
            cur = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == "model":
            cur = {"horizon": horizon, "columns": cells[1:], "rows": []}
            tables.append(cur)
        elif cur is not None and not set(line) <= set("|-: "):
            cur["rows"].append({"model": cells[0], "values": dict(zip(cur["columns"], cells[1:], strict=True))})
    return tables


# ---------------------------------------------------------------- run


def default_run_id(batch: int) -> str:
    return f"p0_b{batch}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}"


def _config_copy(baseline_path: Path, splits_path: Path) -> str:
    parts = []
    for p in (baseline_path, splits_path):
        parts.append(f"# verbatim copy of {p.name} (sha256_lf {mf.sha256_lf(p)})\n"
                     + p.read_text(encoding="utf-8").rstrip("\n") + "\n")
    return "---\n".join(parts)


def _seeds(ctx: RunContext) -> dict:
    """Seeds per model: the seed-averaged list (lgbm, xgb), else the configs' fixed seed, else [] (no RNG)."""
    # REQ: SPEC-§9-06, SPEC-§8.2-11
    models = {}
    for m in ctx.models:
        if m in ctx.seeds:
            models[m] = [int(s) for s in ctx.seeds[m]]
        else:
            models[m] = sorted({int(c["seed"]) for c in ctx.grids[m] if "seed" in c})
    return {"bootstrap": BOOT_SEED, "models": models}


def run_p0(*, snapshot: str = "s0_v4", batch: int = 1, models: Sequence[str] | None = None,
           run_id: str | None = None, n_jobs: int | None = None,
           baseline_path: str | Path = DEFAULT_BASELINE, splits_path: str | Path = DEFAULT_SPLITS,
           data_root: str | Path = DEFAULT_DATA_ROOT, out_root: str | Path = DEFAULT_OUT_ROOT,
           argv: Sequence[str] | None = None) -> Path:
    started_at = mf.utc_now()
    argv = list(sys.argv) if argv is None else [str(a) for a in argv]
    run_id = run_id or default_run_id(int(batch))
    out_root = Path(out_root)
    final = out_root / run_id
    if final.exists():
        raise FileExistsError(f"{final} exists; runs are never overwritten")
    if n_jobs is None:
        n_jobs = max(1, (os.cpu_count() or 3) - 2)
    if int(batch) in SEQUENTIAL_BATCHES:
        n_jobs = 1  # batch 2 (deep, GPU) runs sequentially
        from src.tchin.models.baselines.deep import resolve_device

        resolve_device()  # no silent CPU fallback: raise before any work if CUDA is missing
    ctx = prepare_context(snapshot=snapshot, batch=batch, models=models, baseline_path=baseline_path,
                          splits_path=splits_path, data_root=data_root)
    git = mf.git_info()
    log.info("P0 run %s started: snapshot=%s batch=%s models=%s folds=%d n_jobs=%d", run_id, snapshot, batch,
             ctx.models, len(ctx.folds), int(n_jobs))
    pred, extra = execute(ctx, int(n_jobs))
    for m, t in extra["timing"].items():
        log.info("model %s: fit+predict %.1f s", m, t["total_seconds"])
    metrics = compute_metrics(pred, ctx)

    out_root.mkdir(parents=True, exist_ok=True)
    tmp = out_root / f".tmp-{run_id}-{uuid.uuid4().hex}"
    tmp.mkdir()
    try:
        (tmp / "config.yaml").write_text(_config_copy(ctx.baseline_path, ctx.splits_path), encoding="utf-8")
        pred.to_parquet(tmp / "predictions.parquet", index=False)
        metrics.to_csv(tmp / "metrics.csv", index=False)
        if ctx.panel_rows:
            everyone = pd.concat(ctx.panel_rows, ignore_index=True)
            assert_pre_p(pd.DatetimeIndex(everyone["date"]), ctx.cfg)
            everyone.to_parquet(tmp / "panel_predictions.parquet", index=False)
            panel_metrics(everyone).to_csv(tmp / "panel_metrics.csv", index=False)
        if ctx.hybrid_rows:
            pd.DataFrame(ctx.hybrid_rows).to_csv(tmp / "hybrid.csv", index=False)
        if ctx.refit_days:
            compare_refits(pred, ctx).to_csv(tmp / "refit_comparison.csv", index=False)
        (tmp / "summary.md").write_text(render_summary(tmp / "metrics.csv", run_id, int(batch)),
                                        encoding="utf-8")
        env = mf.environment()
        manifest = {
            "run_id": run_id, **git,
            "snapshot_version": snapshot, "snapshot_sha256": ctx.snapshot["sha256"], "snapshot": ctx.snapshot,
            "seeds": _seeds(ctx), "python": env["python"], "platform": env["platform"],
            "packages": env["packages"], "started_at": started_at, "models": ctx.models, "batch": int(batch),
            "refit_days": list(ctx.refit_days), **({"panel": ctx.panel_info} if ctx.panel_info else {}),
            "horizons": list(ctx.horizons), "p_start": ctx.cfg.p_start.isoformat(),
            "predictions_sha256": mf.sha256_file(tmp / "predictions.parquet"),
            "metrics_sha256": mf.sha256_file(tmp / "metrics.csv"),
            **({"panel_predictions_sha256": mf.sha256_file(tmp / "panel_predictions.parquet")}
               if (tmp / "panel_predictions.parquet").exists() else {}),
            "selection_criterion": SELECTION_CRITERION, "block_len_rule": BLOCK_LEN_RULE,
            "n_boot": N_BOOT, "n_jobs": int(n_jobs), "fold_count": len(ctx.folds),
            "folds": [{"fold": f.fold_id,
                       "train": [str(f.train[0].date()), str(f.train[-1].date())],
                       "search": [str(f.search[0].date()), str(f.search[-1].date())],
                       "confirm": [str(f.confirm[0].date()), str(f.confirm[-1].date())],
                       "n_train": len(f.train), "n_search": len(f.search), "n_confirm": len(f.confirm)}
                      for f in ctx.folds],
            "unconverged": extra["unconverged"], "selection": extra["selection"],
            "feature_count": len(ctx.feature_columns),
            # REQ: SPEC-§9-06 — argv, clock (fit+predict wall seconds), warnings, LF-normalized config hashes
            "argv": argv, "timing": extra["timing"], "warnings": extra["warnings"],
            "config_files": {"baseline": {"path": _rel(ctx.baseline_path),
                                          "sha256_lf": mf.sha256_lf(ctx.baseline_path)},
                             "splits": {"path": _rel(ctx.splits_path), "sha256_lf": mf.sha256_lf(ctx.splits_path)},
                             **({"tchin_groups": {"path": _rel(TCHIN_GROUPS), "sha256_lf": mf.sha256_lf(TCHIN_GROUPS)}}
                                if any(is_tchin(m) for m in ctx.models) else {})},
        }
        manifest["finished_at"] = mf.utc_now()
        mf.write_json(tmp / "manifest.json", manifest)
        if final.exists():
            raise FileExistsError(f"{final} appeared during the run")
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    log.info("P0 run %s finished: %s", run_id, final)
    return final


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P0 baselines: nested walk-forward search/confirm (P never used)")
    ap.add_argument("--snapshot", default="s0_v4")
    ap.add_argument("--batch", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-jobs", type=int, default=None, help="default: os.cpu_count() - 2")
    ap.add_argument("--baseline-config", default=str(DEFAULT_BASELINE))
    ap.add_argument("--splits", default=str(DEFAULT_SPLITS))
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    a = ap.parse_args(argv)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Call through the importable module so pool workers unpickle functions by module path, not __main__.
    from src.tchin.train import run_p0 as runner

    out = runner.run_p0(snapshot=a.snapshot, batch=a.batch, models=a.models, run_id=a.run_id, n_jobs=a.n_jobs,
                 baseline_path=a.baseline_config, splits_path=a.splits, data_root=a.data_root,
                 out_root=a.out_root, argv=list(sys.argv) if argv is None else ["run_p0", *argv])
    print(f"P0 run written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
