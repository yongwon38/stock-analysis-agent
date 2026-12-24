"""Linear skip (R0): Ridge / Elastic Net on z, expanding cross-fit residuals, pair screening."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Ridge

# 10 settings, the same number of trials as every other candidate. Penalties are per observation.
GRID = ([{"kind": "ridge", "alpha": a} for a in (0.01, 0.1, 0.3, 1.0, 3.0, 10.0)]
        + [{"kind": "enet", "alpha": a, "l1_ratio": 0.5} for a in (0.003, 0.01, 0.03, 0.1)])


def fit_linear(z: np.ndarray, target: np.ndarray, cfg: dict) -> np.ndarray:
    """beta without intercept: the level belongs to the historical mean. ``target`` is in units of s_h."""
    if cfg["kind"] == "ridge":
        return Ridge(alpha=cfg["alpha"] * len(z), fit_intercept=False).fit(z, target).coef_
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return ElasticNet(alpha=cfg["alpha"], l1_ratio=cfg["l1_ratio"], fit_intercept=False,
                          max_iter=5000).fit(z, target).coef_


def crossfit_residual(z: np.ndarray, target: np.ndarray, rows: np.ndarray, h: int, cfg: dict,
                      blocks: int = 5) -> np.ndarray:
    """Actual residuals of an expanding linear fit: block b is forecast from labels matured before it starts.

    Returns an array over all days, NaN for the first block (nothing earlier to fit on) and for unused rows.
    """
    # REQ: RA-SPEC-§4 (expanding cross-fit residual), RA-SPEC-§3 (label maturity)
    out = np.full(len(z), np.nan)
    parts = np.array_split(rows, blocks)
    for part in parts[1:]:
        past = rows[rows + h < part[0]]
        if len(past) < 100:
            continue
        out[part] = target[part] - z[part] @ fit_linear(z[past], target[past], cfg)
    return out


def screen_pairs(u: np.ndarray, resid: np.ndarray, rows: np.ndarray, budget: int) -> np.ndarray:
    """Top pairs by the largest |correlation| of the training OOF residual with u_jr * u_ks. Training rows only."""
    rows = rows[np.isfinite(resid[rows])]
    n, p, r = len(rows), u.shape[1], u.shape[2]
    a = u[rows].reshape(n, p * r)
    e = resid[rows] - resid[rows].mean()
    cross = a.T @ (a * e[:, None]) / n
    mean = a.T @ a / n
    sd = np.sqrt(np.maximum((a ** 2).T @ (a ** 2) / n - mean ** 2, 1e-12))
    score = np.abs(cross / sd).reshape(p, r, p, r).max(axis=(1, 3))
    j, k = np.triu_indices(p, 1)
    top = np.argsort(-score[j, k], kind="stable")[:budget]
    return np.column_stack([j[top], k[top]])


def all_pairs(p: int) -> np.ndarray:
    return np.column_stack(np.triu_indices(p, 1))
