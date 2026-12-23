"""Point-forecast and direction metrics, computed per horizon only.

# REQ: SPEC-§8.1-09, PAPER-§7.2-05
# REQ: SPEC-§8.1-10 (metrics are per-horizon; there is deliberately no function that
#      averages raw losses across horizons)

All functions drop pairs where any input is NaN and raise ValueError on length mismatch.
"""
from __future__ import annotations

import numpy as np


def _clean(*arrays) -> list[np.ndarray]:
    arrs = [np.asarray(a, dtype=float).ravel() for a in arrays]
    if len({a.shape[0] for a in arrs}) != 1:
        raise ValueError(f"length mismatch: {[a.shape[0] for a in arrs]}")
    ok = np.ones(arrs[0].shape[0], dtype=bool)
    for a in arrs:
        ok &= ~np.isnan(a)
    return [a[ok] for a in arrs]


def r2_oos(y, yhat, y_bench) -> float:
    """R2_OOS,h = 1 - sum (y-yhat)^2 / sum (y-yhat_base)^2 (paper p.8, PAPER-§7.2-05).

    `y_bench` is the benchmark forecast (historical mean per SPEC-§8.1-09); building it
    from information available at each cutoff is the baseline's job, not this function's.
    """
    y, yhat, yb = _clean(y, yhat, y_bench)
    return float(1.0 - np.sum((y - yhat) ** 2) / np.sum((y - yb) ** 2))


def mae(y, yhat) -> float:
    y, yhat = _clean(y, yhat)
    return float(np.mean(np.abs(y - yhat)))


def rmse(y, yhat) -> float:
    y, yhat = _clean(y, yhat)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def _sign_pairs(y, yhat) -> tuple[np.ndarray, np.ndarray]:
    y, yhat = _clean(y, yhat)
    keep = (y != 0) & (yhat != 0)
    return np.sign(y[keep]), np.sign(yhat[keep])


def direction_excluded_count(y, yhat) -> int:
    """Number of non-NaN pairs excluded from direction metrics because y == 0 or yhat == 0.

    Companion to directional_accuracy / mcc, which exclude exact-zero pairs (about 3.8% of
    real daily returns are exactly zero). Report this count next to those metrics.
    """
    y, yhat = _clean(y, yhat)
    return int(np.sum((y == 0) | (yhat == 0)))


def directional_accuracy(y, yhat) -> float:
    """Share of pairs with sign(y) == sign(yhat); zero pairs excluded. NaN if none left."""
    s, sh = _sign_pairs(y, yhat)
    return float(np.mean(s == sh)) if s.size else float("nan")


def mcc(y, yhat) -> float:
    """Matthews correlation of sign(y) vs sign(yhat) (up = positive); zero pairs excluded.

    Returns 0.0 when undefined (zero denominator).
    """
    s, sh = _sign_pairs(y, yhat)
    tp = float(np.sum((s > 0) & (sh > 0)))
    tn = float(np.sum((s < 0) & (sh < 0)))
    fp = float(np.sum((s < 0) & (sh > 0)))
    fn = float(np.sum((s > 0) & (sh < 0)))
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else float((tp * tn - fp * fn) / den)


def direction_metrics(y, yhat, h: int, n_boot: int = 2000, seed: int = 0) -> dict:
    """Binary up/down evaluation at horizon h against the constant "always up" call.

    # REQ: PAPER-§7.2-05 (Directional Accuracy / MCC per horizon); the always-up comparison is a user addition.
    Inputs are date-ordered. Pairs with y == 0 or yhat == 0 have no direction and are excluded.
    ``dir_hit_edge`` = hit rate - always-up hit rate on the same rows, with a circular block bootstrap CI
    (block max(5, h), because h-day labels overlap). ``dir_balanced_accuracy`` is the mean of the hit rates
    on up and on down outcomes: 0.5 for any constant call. ``dir_hit_rate_when_*`` are the recalls;
    ``dir_precision_up`` / ``_down`` are the shares of up / down calls that came true.
    """
    from src.tchin.evaluation.bootstrap import block_bootstrap_ci

    s, sh = _sign_pairs(y, yhat)
    keys = ("dir_hit_rate", "dir_always_up_rate", "dir_hit_edge", "dir_hit_edge_ci_lo", "dir_hit_edge_ci_hi",
            "dir_hit_rate_when_up", "dir_hit_rate_when_down", "dir_balanced_accuracy", "dir_called_up_rate",
            "dir_precision_up", "dir_precision_down")
    if s.size == 0:
        return {"dir_n": 0, **dict.fromkeys(keys, float("nan"))}
    hit, up = (s == sh).astype(float), (s > 0).astype(float)
    lo, hi = block_bootstrap_ci(hit - up, block_len=max(5, int(h)), n_boot=n_boot, seed=seed)
    on_up = float(hit[s > 0].mean()) if (s > 0).any() else float("nan")
    on_down = float(hit[s < 0].mean()) if (s < 0).any() else float("nan")
    prec_up = float(hit[sh > 0].mean()) if (sh > 0).any() else float("nan")
    prec_down = float(hit[sh < 0].mean()) if (sh < 0).any() else float("nan")
    vals = (hit.mean(), up.mean(), (hit - up).mean(), lo, hi, on_up, on_down, (on_up + on_down) / 2,
            (sh > 0).mean(), prec_up, prec_down)
    return {"dir_n": int(s.size), **{k: float(v) for k, v in zip(keys, vals, strict=True)}}
