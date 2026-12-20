"""Date-block bootstrap, HAC mean test and non-overlapping subsampling.

# REQ: SPEC-§8.1-06 (overlapping long-horizon targets are never treated as IID)
# REQ: SPEC-§8.1-07, PAPER-§7.2-04 (date-block bootstrap AND HAC; no IID bootstrap)
# REQ: SPEC-§8.1-08 (non-overlapping evaluation reported as auxiliary; block-length sensitivity)
# REQ: SPEC-§8.1-10, PAPER-§7.2-05 (applied per horizon to a loss differential)

`loss_diff` is a per-date loss differential (model loss minus baseline loss), one value per
date; asset-level losses for one date must be aggregated to the date before calling.
NaNs are dropped.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _finite(x) -> np.ndarray:
    x = np.asarray(x, dtype=float).ravel()
    return x[~np.isnan(x)]


def block_bootstrap_ci(loss_diff, block_len: int, n_boot: int = 2000,
                       alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile CI of the mean via a moving-block circular bootstrap.

    Blocks of `block_len` consecutive dates start at uniformly drawn positions and wrap
    around the end; resampled series are truncated to the original length.
    Deterministic for a given seed.
    """
    x = _finite(loss_diff)
    n = x.size
    if n == 0:
        raise ValueError("empty loss_diff")
    if block_len < 1:
        raise ValueError("block_len must be >= 1")
    b = min(block_len, n)
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // b)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(b)[None, None, :]) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def block_len_sensitivity(loss_diff, lens=(5, 20, 60, 120), **kw) -> dict:
    """CI for each block length: {len: (lo, hi)}."""
    return {int(L): block_bootstrap_ci(loss_diff, int(L), **kw) for L in lens}


def non_overlapping_subsample(index, h: int):
    """Every h-th position starting from the first (auxiliary report, SPEC-§8.1-08)."""
    if h < 1:
        raise ValueError("h must be >= 1")
    return index[::h]


def hac_mean_test(loss_diff, lag: int | None = None, h: int | None = None) -> dict:
    """Newey-West (Bartlett kernel) test of mean(loss_diff) == 0.

    Long-run variance = g0 + 2 * sum_{j=1..L} (1 - j/(L+1)) g_j with g_j the biased
    autocovariances; Var(mean) = LRV / n (no small-sample correction, matching
    statsmodels cov_type="HAC", use_correction=False). p-value is two-sided normal.
    Default lag L = max(h - 1, floor(4 (n/100)^(2/9))): the Newey-West plug-in rule, floored
    at h - 1 because h-day overlapping targets induce MA(h-1) dependence in the loss
    differential. h defaults to 1. L is capped at n - 1.
    """
    x = _finite(loss_diff)
    n = x.size
    if n < 2:
        raise ValueError("need at least 2 observations")
    if lag is None:
        lag = max((h or 1) - 1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    lag = int(min(lag, n - 1))
    mean = float(x.mean())
    d = x - mean
    lrv = float(d @ d) / n
    for j in range(1, lag + 1):
        lrv += 2 * (1 - j / (lag + 1)) * float(d[j:] @ d[:-j]) / n
    se = float(np.sqrt(lrv / n))
    t = mean / se if se > 0 else float("nan")
    p = float(2 * stats.norm.sf(abs(t))) if se > 0 else float("nan")
    return {"mean": mean, "hac_se": se, "t_stat": t, "p_value": p, "lag": lag}
