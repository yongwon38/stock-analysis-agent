"""Fixed lag basis with exact 1/5/20-day columns, mask normalization and the projection check (RA-SPEC §7, §10.1)."""
from __future__ import annotations

import numpy as np

WINDOWS = {4: (1, 5, 20, 120), 8: (1, 2, 3, 5, 10, 20, 60, 120)}
# Shorter inputs (user-approved comparison 2026-12-24): the same R, the exact 1/5/20-day columns stay
SHORT = {60: {4: (1, 5, 20, 60), 8: (1, 2, 3, 5, 10, 20, 40, 60)},
         20: {4: (1, 5, 10, 20), 8: (1, 2, 3, 5, 7, 10, 15, 20)}}
EPS = 1e-8


def box_basis(lookback: int, r: int) -> np.ndarray:
    """B [L, R]: column r is 1 for the last w_r days (lag 0 = the origin day). Contains exact 1/5/20-day sums."""
    windows = SHORT.get(lookback, WINDOWS)
    if r not in windows or lookback < windows[r][-1]:
        raise ValueError(f"R must be one of {sorted(WINDOWS)} and L one of {sorted(SHORT)} or >= 120")
    lag = np.arange(lookback)[:, None]
    return (lag < np.asarray(windows[r])[None, :]).astype(float)


def project(x: np.ndarray, observed: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """u[t, j, r] = sum_l B m x / (eps + sum_l |B| m); rows without a full window are NaN. Uses days <= t only."""
    n, p = x.shape
    lookback, r = basis.shape
    m = observed.astype(float)
    xm = np.where(observed, x, 0.0)
    out = np.full((n, p, r), np.nan)
    if n < lookback:
        return out
    for k in range(r):
        num = np.zeros((n, p))
        den = np.zeros((n, p))
        w = int(basis[:, k].sum())
        if np.array_equal(basis[:, k], (np.arange(lookback) < w).astype(float)):  # box: cumulative sums
            cx, cm = np.vstack([np.zeros(p), xm.cumsum(0)]), np.vstack([np.zeros(p), m.cumsum(0)])
            num[w - 1:], den[w - 1:] = cx[w:] - cx[:-w], cm[w:] - cm[:-w]
        else:
            for j in range(lookback):
                num[j:] += basis[j, k] * xm[: n - j]
                den[j:] += abs(basis[j, k]) * m[: n - j]
        out[:, :, k] = num / (EPS + den)
    out[: lookback - 1] = np.nan
    return out


def projection_check(u: np.ndarray, exact: np.ndarray, train: np.ndarray, holdout: np.ndarray) -> dict:
    """R2 and amplitude ratio of the least-squares projection of an exact recent return on the basis."""
    a = np.column_stack([np.ones(len(u)), u])
    ok = np.isfinite(a).all(1) & np.isfinite(exact)
    tr, ho = train & ok, holdout & ok
    coef, *_ = np.linalg.lstsq(a[tr], exact[tr], rcond=None)
    out = {}
    for name, rows in (("train", tr), ("holdout", ho)):
        y, f = exact[rows], a[rows] @ coef
        out[f"{name}_r2"] = float(1 - ((y - f) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        out[f"{name}_amplitude"] = float(f.std() / y.std())
        out[f"{name}_n"] = int(rows.sum())
    return out
