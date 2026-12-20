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
