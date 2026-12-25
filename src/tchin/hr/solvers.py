"""Penalized least squares on a weighted Gram matrix. All penalties are per observation."""
from __future__ import annotations

import numpy as np


def gram(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(X'WX / sum w, X'WY / sum w) for y [n, e]."""
    w = np.ones(len(x)) if w is None else w
    xw = x * w[:, None]
    return xw.T @ x / w.sum(), xw.T @ y / w.sum()


def ridge(g: np.ndarray, c: np.ndarray, alphas) -> np.ndarray:
    """[len(alphas), d, e]: argmin mean w (y - xb)^2 + alpha |b|^2."""
    # REQ: HR-SPEC-§5.2 (Omega_C = rho_C |gamma|^2)
    lam, q = np.linalg.eigh(g)
    lam, qc = np.clip(lam, 0, None), q.T @ c
    return np.stack([q @ (qc / (lam + a)[:, None]) for a in alphas])


def proximal(g: np.ndarray, c: np.ndarray, alpha: float, l1_ratio: float = 1.0, groups: np.ndarray | None = None,
             iters: int = 3000, tol: float = 1e-9) -> np.ndarray:
    """FISTA for (1/2) mean (y - xb)^2 + alpha (l1_ratio |b|_1 + (1 - l1_ratio)/2 |b|^2), the elastic net of scikit-learn.

    With ``groups`` the l1 term is sum_g sqrt(size_g) |b_g|_2 (group lasso).
    """
    l2 = alpha * (1 - l1_ratio)
    step = 1 / (np.linalg.eigvalsh(g)[-1] + l2 + 1e-12)
    b = q = np.zeros_like(c)
    t = 1.0
    if groups is not None:
        ind = (groups[:, None] == np.unique(groups)[None, :]).astype(float)
        root = np.sqrt(ind.sum(0))
    for _ in range(iters):
        a = q - step * (g @ q + l2 * q - c)
        if groups is None:
            new = np.sign(a) * np.maximum(np.abs(a) - step * alpha * l1_ratio, 0)
        else:
            norm = np.sqrt(ind.T @ a ** 2)
            keep = np.maximum(1 - step * alpha * l1_ratio * root[:, None] / np.maximum(norm, 1e-300), 0)
            new = a * (ind @ keep)
        t2 = (1 + (1 + 4 * t * t) ** 0.5) / 2
        q, gap, b, t = new + (t - 1) / t2 * (new - b), np.abs(new - b).max(initial=0), new, t2
        if gap < tol:
            break
    return b
