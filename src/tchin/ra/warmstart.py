"""Starting values of the CHIN core: a lasso on the same terms, fitted to realized returns of the training rows.

The model form, the objective and the targets are unchanged; only the point where the optimizer starts differs.
A product of small random factors (w * v_j * v_k) learns a weak pair too slowly. No output of the lasso is a target.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor

BLOCKS, ALPHAS, ITERS, DENSE, MIN_FIT = 5, 14, 400, 6000, 200


def own_index(r: int) -> tuple[Tensor, Tensor]:
    return torch.triu_indices(r, r).unbind(0)


def design(z: Tensor | None, u: Tensor, pairs: Tensor) -> Tensor:
    """[n, d]: linear skip (if joint), u, lag x lag inside a group, u_j x u_k of every candidate pair."""
    n, i = len(u), own_index(u.shape[2])
    parts = [] if z is None else [z]
    parts += [u.reshape(n, -1), (u[:, :, i[0]] * u[:, :, i[1]]).reshape(n, -1),
              (u[:, pairs[:, 0], :, None] * u[:, pairs[:, 1], None, :]).reshape(n, -1)]
    return torch.cat(parts, 1)


def _lasso(x: Tensor, y: Tensor, keep: Tensor, alphas: Tensor) -> Tensor:
    """FISTA for min mean((y - xb)^2)/2 + alpha |b|_1 on the kept rows, one column per alpha. x, y centered."""
    x, y = x[keep], y[keep]
    n, d = x.shape
    b = x.T @ y / n
    if d <= DENSE:
        g = x.T @ x / n
        mul = lambda w: g @ w  # noqa: E731
    else:
        mul = lambda w: x.T @ (x @ w) / n  # noqa: E731
    v = torch.ones(d, 1, device=x.device)
    for _ in range(30):
        v = mul(v)
        v = v / v.norm()
    step = 1 / (1.05 * mul(v).norm())
    w = q = torch.zeros(d, len(alphas), device=x.device)
    t = 1.0
    for _ in range(ITERS):
        a = q - step * (mul(q) - b[:, None])
        new = a.sign() * (a.abs() - step * alphas).clamp(min=0)
        t2 = (1 + (1 + 4 * t * t) ** 0.5) / 2
        q, w, t = new + (t - 1) / t2 * (new - w), new, t2
    return w


def lasso_cv(z: Tensor | None, u: Tensor, pairs: Tensor, y: Tensor, days: np.ndarray, h: int, *,
             inner_features: Callable[[int], tuple[Tensor | None, Tensor]] | None = None) -> Tensor:
    """Coefficients [d] of ``design(z, u, pairs)``; rows are in time order.

    Alpha is chosen as a fraction of the smallest all-zero alpha. The rows are cut into contiguous blocks; every
    block after the first is forecast by a fit on the earlier rows whose label ends before the block starts, with
    centers, scales and the alpha scale of those rows only. Blocks with fewer than MIN_FIT such rows are skipped.
    For the sparse model, inner_features fits preprocessing on dates before each block's first origin
    and returns features aligned with days. The supplied z and u are used for the final fit.
    """
    # REQ: RA-SPEC-§10.3-01, RA-SPEC-§10.3-02 (chronological, immature labels purged at the inner boundary)
    def scaled(x: Tensor | None, fit: Tensor) -> Tensor | None:
        return None if x is None else (x - x[fit].mean(0)) / x[fit].std(0).clamp(min=1e-6)

    def fitted(x: Tensor, fit: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x, t = scaled(x, fit), y - y[fit].mean()
        top = (x[fit].T @ t[fit] / fit.sum()).abs().max()
        return x, t, _lasso(x, t, fit, top * ladder)

    ladder = torch.logspace(0, -1.7, ALPHAS, device=y.device, dtype=y.dtype)
    err, used = torch.zeros_like(ladder), 0
    for part in np.array_split(np.arange(len(days)), BLOCKS)[1:]:
        cutoff = int(days[part[0]])
        past = torch.as_tensor(days + h < cutoff, device=y.device)
        if int(past.sum()) < MIN_FIT:
            continue
        inner_z, inner_u = (z, u) if inner_features is None else inner_features(cutoff)
        x, t, w = fitted(design(scaled(inner_z, past), scaled(inner_u, past), pairs), past)
        at = torch.as_tensor(part, device=y.device)
        err, used = err + (t[at, None] - x[at] @ w).square().sum(0), used + 1
    if not used:
        raise ValueError(f"no block has {MIN_FIT} earlier rows to choose alpha from")
    x = design(z, u, pairs)
    return fitted(x, torch.ones(len(y), dtype=torch.bool, device=y.device))[2][:, err.argmin()] / x.std(0).clamp(min=1e-6)


def factorize(c: Tensor, pairs: Tensor, scale: Tensor, v: Tensor, steps: int = 1500) -> tuple[Tensor, Tensor]:
    """v [p, r, q], w [out, E, q] with sum_q w_q v_j,q v_k,q' close to c [out, E, r, r]; v is shared by all pairs."""
    used = c.abs().sum((-1, -2)) > 0
    v0 = v.detach().clone()
    v = v0.clone().requires_grad_(True)
    w = torch.full((*c.shape[:2], v.shape[2]), 0.05, device=c.device).requires_grad_(True)
    if used.any():
        opt = torch.optim.Adam([v, w], lr=0.02)
        norm = (c * scale).square().sum() + 1e-12
        for _ in range(steps):
            opt.zero_grad()
            fit = torch.einsum("oeq,erq,esq->oers", w * used[..., None], v[pairs[:, 0]], v[pairs[:, 1]])
            (((fit - c) * scale).square().sum() / norm).backward()
            opt.step()
    touched = torch.zeros(len(v0), dtype=torch.bool, device=c.device)
    touched[pairs[used.any(0)].flatten()] = True
    return torch.where(touched[:, None, None], v.detach(), v0), w.detach() * used[..., None]


def start(params: dict[str, Tensor], z: Tensor, u: Tensor, y: Tensor, rows: list[np.ndarray], pairs: Tensor,
          h: list[int]) -> None:
    """Overwrite beta, main_lin, main_quad, v and w of every member in place."""
    members, n_out = y.shape[0], y.shape[2]
    p, r = u.shape[1:]
    joint = "beta" in params
    nz, nq = (z.shape[1] if joint else 0), r * (r + 1) // 2
    for e in range(members):
        c = []
        for o in range(n_out):
            at = torch.as_tensor(rows[e], device=u.device)
            at = at[torch.isfinite(y[e, at, o])]
            c.append(lasso_cv(z[at] if joint else None, u[at], pairs[e], y[e, at, o], at.cpu().numpy(), h[e]))
        lin, main, quad, pair = torch.stack(c).split([nz, p * r, p * nq, len(pairs[e]) * r * r], dim=1)
        if joint:
            params["beta"][e] = lin
        params["main_lin"][e] = main.reshape(n_out, p, r)
        params["main_quad"][e] = quad.reshape(n_out, p, nq)
        sd = u[at].std(0)
        scale = sd[pairs[e][:, 0], :, None] * sd[pairs[e][:, 1], None, :]
        gate = torch.tanh(params["gate_b"][e])  # the static part of the gate multiplies every pair
        v, w = factorize(pair.reshape(n_out, -1, r, r) / gate[..., None, None], pairs[e], scale, params["v"][e])
        params["v"][e], params["w"][e] = v, w
