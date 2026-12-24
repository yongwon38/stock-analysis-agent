"""Hybrid: a base model's forecast corrected by T-CHIN, mu = mu_base + lambda_h * delta_mu.

# REQ: SPEC-§7-10, PAPER-§7.1-03 (the formula; the correction is trained on out-of-fold base forecasts)
# REQ: SPEC-§7-11, PAPER-§7.1-05 (cold start, training-serving shift, lambda fixed on the development window)
# REQ: SPEC-§7-12, PAPER-§7.1-04 (only the correction is intrinsically explained)

The source corrects the location only, so scale and df stay the base's. Every base forecast, for training rows
and for served rows alike, comes from a fit on earlier days only: the base is refit at the start of each block of
``step_days`` and forecasts that block. Rows before the first block have no base forecast and train nothing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.tchin.evaluation.calibration import Dist, nll
from src.tchin.models.baselines import build_baseline, prepare_X, slice_block
from src.tchin.train.walk_forward import label_mask

LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)  # fixed before any run; 0 is the base itself
COLD_START_DAYS = 500                  # the first base fit has at least this many days


@dataclass
class BaseForecasts:
    """Out-of-fold base forecasts by config; NaN before ``starts[0]``."""

    starts: list[int]
    loc: np.ndarray        # [config, day, horizon]
    scale: np.ndarray
    df: np.ndarray
    converged: np.ndarray  # [config, day, horizon]: did the fit behind this day's forecast converge


def block_starts(first_starts: list[int], step: int) -> list[int]:
    """The folds' own refit days, extended backward by ``step`` while the cold start allows it."""
    out = sorted(set(first_starts))
    while out[0] - step >= COLD_START_DAYS:
        out.insert(0, out[0] - step)
    return out


def base_forecasts(frame: pd.DataFrame, dates: pd.DatetimeIndex, features: list[str], name: str, grid: list[dict],
                   horizons: tuple[int, ...], starts: list[int], end: int) -> BaseForecasts:
    """Fit each config on days [0, s) with labels that end before day s, forecast [s, next start)."""
    # REQ: SPEC-§1.2-02, SPEC-§1.2-06, SPEC-§8.1-02
    shape = (len(grid), len(frame), len(horizons))
    out = BaseForecasts(list(starts), *(np.full(shape, np.nan) for _ in range(3)), np.zeros(shape, dtype=bool))
    for s, stop in zip(starts, [*starts[1:], end], strict=True):
        prepared = {}
        for c, params in enumerate(grid):
            for k, h in enumerate(horizons):
                m = build_baseline(name, {**params, "horizon": h})
                if m.dist_source != "native":
                    raise ValueError(f"hybrid base {name!r} has no distribution of its own")
                w = getattr(m, "winsorize_input", True)
                if w not in prepared:
                    prepared[w] = prepare_X(frame, train_index=frame.index[:s], feature_columns=features, winsorize=w)
                X = prepared[w]
                y = frame[f"y_h{h}"].where(label_mask(dates, h, dates[s]))
                m.fit(slice_block(X, 0, s), y.iloc[:s])
                d = m.predict(slice_block(X, 0, stop))
                for dst, src in ((out.loc, d.loc), (out.scale, d.scale), (out.df, d.df)):
                    dst[c, s:stop, k] = np.broadcast_to(np.asarray(src, dtype=float), (stop,))[s:]
                out.converged[c, s:stop, k] = m.converged_
    return out


def corrected(loc: np.ndarray, delta: np.ndarray, lam: np.ndarray) -> np.ndarray:
    return loc + np.asarray(lam) * delta


def choose_lambda(y: np.ndarray, loc: np.ndarray, delta: np.ndarray, scale: np.ndarray, df: np.ndarray) -> float:
    """The lambda with the lowest mean NLL on the given (search) rows; ties go to the smaller correction."""
    scores = [nll(y, Dist("t", corrected(loc, delta, lam), scale, df)) for lam in LAMBDAS]
    return LAMBDAS[int(np.argmin(scores))]


def simple_ensemble(a: pd.DataFrame, b: pd.DataFrame, name: str) -> pd.DataFrame:
    """Equal-weight average of two models' saved Student-t parameters on their common rows (SPEC-§7-13)."""
    key = ["horizon", "fold", "date"]
    m = a.merge(b[[*key, "y", "loc", "scale", "df"]], on=key, suffixes=("", "_b"), validate="one_to_one")
    if not np.allclose(m["y"], m["y_b"]):
        raise ValueError("the two runs have different labels")
    for c in ("loc", "scale", "df"):
        m[c] = (m[c] + m[f"{c}_b"]) / 2
    return m[[c for c in m if not c.endswith("_b")]].assign(model=name)
