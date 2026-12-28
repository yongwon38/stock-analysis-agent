"""GL-CHIN on a few derived variables (configs/gl_chin_derived.yaml).

Global: f = b + sum beta_j z_j + sum_{j<k} alpha_jk z_j z_k with squared error (time weight, shared shock of a day), ridge on beta, L1 on alpha.
z_j is the last value of variable j (static) or W_j' Phi' x_j of its last 60 days (temporal). Sector and Local correct the coefficients.
"""
# REQ: SPEC-§1.2-06, SPEC-§2.1-07, SPEC-§8.1-02
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from src.tchin.gl import sense as se
from src.tchin.gl.own import adapter, block_weights, path
from src.tchin.model.temporal_basis import lag_basis

CHUNK = 100_000


# ------------------------------------------------------------------ encoder


def paths(x: Tensor, days: int, q: int, fit: Tensor) -> Tensor:
    """[n, p, 1 + q] last value and ``q`` lag splines over the last ``days`` rows of the scaled ``x`` [n, p], mean 0 and sd 1 over the ``fit`` rows,
    the splines without their part that the last value explains.
    The first ``days`` - 1 rows of a stock mix two stocks and must not be used."""
    psi = lag_basis(days, q)[0].to(x.device, x.dtype)
    wide = torch.nn.functional.pad(x.T[:, None], (days - 1, 0))
    s = torch.nn.functional.conv1d(wide, psi.flip(0).T[:, None])                    # [p, q, n]
    out = torch.cat([x[:, :, None], s.permute(2, 0, 1)], 2)
    norm = lambda v, f: (v - f.mean(0)) / torch.where(f.std(0, unbiased=False) > 1e-6, f.std(0, unbiased=False), torch.inf)  # noqa: E731
    for j in range(out.shape[1]):
        v = out[:, j].double()
        v = norm(v, v[fit])
        rest = v[:, 1:] - v[:, :1] * (v[fit, :1] * v[fit, 1:]).mean(0)
        out[:, j] = torch.cat([v[:, :1], norm(rest, rest[fit])], 1).to(out.dtype)
    return out


def first_weights(p: int, k: int, device) -> Tensor:
    W = torch.zeros((p, k), device=device)
    W[:, 0] = 1.0
    return W


def encode(phi: Tensor, W: Tensor, fit: Tensor) -> Tensor:
    """[n, p] one number per variable, sd 1 over the ``fit`` rows (the splines and the last value have mean 0 there)."""
    z = torch.einsum("npk,pk->np", phi, W)
    v = (z[fit] ** 2).mean(0)
    return z / torch.where(v > 1e-10, v, torch.ones_like(v)).sqrt()


# ------------------------------------------------------------------ Global


@dataclass
class Part:
    """Rows and weights of a training part. ``w`` sums to one; ``om`` [days] weight of the day mean."""
    y: Tensor
    w: Tensor
    day: Tensor
    om: Tensor
    lag: int


def design(z: Tensor, pairs: Tensor) -> Tensor:
    return torch.cat([z, z[:, pairs[0]] * z[:, pairs[1]]], 1) if pairs.shape[1] else z


def moments(z: Tensor, pairs: Tensor, d: Part) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """(G, b, mean of x, mean of y, chance size of each score): GLS cross products of the main effects and pairs with a free intercept."""
    n, A = len(d.om), z.shape[1] + pairs.shape[1]
    at = torch.nonzero(d.w > 0)[:, 0]
    G, sx, sxy = (torch.zeros(s, dtype=torch.float64, device=z.device) for s in ((A, A), (n, A), (n, A)))
    sy, dw = (torch.zeros(n, dtype=torch.float64, device=z.device) for _ in range(2))
    for c in at.split(CHUNK):
        x, w, y, t = design(z[c], pairs), d.w[c], d.y[c], d.day[c]
        wx = x * w[:, None]
        G += (x.T @ wx).double()
        sx.index_add_(0, t, wx.double())
        sxy.index_add_(0, t, (wx * y[:, None]).double())
        sy.index_add_(0, t, (w * y).double())
        dw.index_add_(0, t, w.double())
    on = dw > 0
    sx, sxy, sy, dw, om = sx[on], sxy[on], sy[on], dw[on], d.om[on].double()
    xd, yd, p = sx / dw[:, None], sy / dw, dw * om
    m, my = p @ xd / p.sum(), p @ yd / p.sum()
    G = G - xd.T @ ((dw * (1 - om))[:, None] * xd) - torch.outer(m, m) * p.sum()
    s = sxy - m * sy[:, None] - my * sx + (dw * my)[:, None] * m - (dw * (1 - om) * (yd - my))[:, None] * (xd - m)      # score of each day
    b = s.sum(0)
    e, v = s - s.mean(0), None
    v = (e**2).sum(0)
    for j in range(1, min(2 * d.lag, len(e) - 1) + 1):
        v = v + 2 * (1 - j / (2 * d.lag + 1)) * (e[j:] * e[:-j]).sum(0)
    v = v.clamp(min=0).sqrt()
    return (G + G.T) / 2, b, m, my, v


def solve(G: Tensor, b: Tensor, noise: Tensor, p: int, l1, fractions, iterations: int = 20000, precision: float = 1e-3) -> tuple[Tensor, dict]:
    """[A, len(l1), len(fractions)] argmin c'Gc - 2b'c + l1 |beta|^2 + l2 sum noise_jk |alpha_jk|; beta is eliminated exactly, alpha by accelerated proximal steps."""
    L, F, A = len(l1), len(fractions), len(G)
    eye = torch.eye(p, dtype=G.dtype, device=G.device)
    Q = torch.linalg.inv(G[:p, :p] + torch.as_tensor(list(l1), dtype=G.dtype, device=G.device)[:, None, None] * eye)          # [L, p, p]
    if A == p:
        return (Q @ b)[:, :, None].expand(L, p, F).permute(1, 0, 2).clone(), {"gap": 0.0, "iterations": 0}
    pen = noise[p:]
    pen = torch.where(pen > 1e-6 * pen.mean(), pen / pen.mean(), torch.ones_like(pen))
    C = G[p:, :p]
    S = (G[p:, p:] - C @ Q @ C.T) / pen[:, None] / pen
    t = ((b[p:] - (C @ (Q @ b[:p])[:, :, None])[:, :, 0]) / pen)[:, :, None]                                                    # [L, P, 1]
    lam = 2 * t.abs().amax(1, keepdim=True) * torch.as_tensor(list(fractions), dtype=G.dtype, device=G.device)
    v = torch.ones((L, A - p, 1), dtype=G.dtype, device=G.device)
    for _ in range(100):
        v = S @ v
        v = v / v.norm(dim=1, keepdim=True).clamp(min=1e-30)
    step = 1 / (2.1 * (v * (S @ v)).sum(1, keepdim=True) + 1e-12)
    a = torch.zeros((L, A - p, F), dtype=G.dtype, device=G.device)
    y, k, i = a, torch.ones((L, 1, F), dtype=G.dtype, device=G.device), 0
    for i in range(iterations):
        if i % 50 == 0:
            r = 2 * (t - S @ a)
            gap = (torch.where(a != 0, (r - lam * a.sign()).abs(), (r.abs() - lam).clamp(min=0)) / lam).max()
            if float(gap) < precision:
                break
        c = y - step * 2 * (S @ y - t)
        new = c.sign() * (c.abs() - step * lam).clamp(min=0)
        k = torch.where(((y - new) * (new - a)).sum(1, keepdim=True) > 0, torch.ones_like(k), k)
        nxt = (1 + (1 + 4 * k * k).sqrt()) / 2
        y, a, k = new + (k - 1) / nxt * (new - a), new, nxt
    al = a / pen[:, None]
    be = Q @ (b[:p, None] - C.T @ al)
    return torch.cat([be, al], 1).permute(1, 0, 2), {"gap": float(gap), "iterations": i}


def improve(phi: Tensor, W: Tensor, z: Tensor, B: Tensor, pairs: Tensor, d: Part, fit: Tensor, fraction: float) -> tuple[Tensor, int]:
    """(new encoder, variables that moved): Gauss-Newton step with the coefficients ``B`` held fixed. The error is fitted on the change of the forecast per
    change of W, d f / d W_jk = (beta_j + sum_l alpha_jl z_l) phi_jk, by a group lasso with one group per variable; ``fraction`` 1 moves nothing."""
    p, q = W.shape[0], W.shape[1] - 1
    beta, A = B[:p].float(), torch.zeros((p, p), device=W.device)
    if pairs.shape[1]:
        A[pairs[0], pairs[1]] = B[p:].float()
    f = z @ beta + ((z @ A) * z).sum(1)
    if not bool((beta != 0).any()):
        return W, 0
    typical = beta.abs().mean()
    slope = torch.where(beta < 0, -1.0, 1.0) * beta.abs().clamp(min=typical)
    J = ((slope + z @ (A + A.T))[:, :, None] * phi[:, :, 1:]).flatten(1)
    G, b, _, _, noise = moments(J, pairs[:, :0], Part(d.y - f, d.w, d.day, d.om, d.lag))
    group = torch.arange(p, device=W.device).repeat_interleave(q)
    step = path(G, b, group, [fraction], weight=block_weights(noise**2, group))[0][:, 0].reshape(p, q).to(W.dtype)
    new = W.clone()
    new[:, 1:] += step
    return new, int((step != 0).any(1).sum())


# ------------------------------------------------------------------ Sector and Local


def correction(x: np.ndarray, e: np.ndarray, day: np.ndarray, time: np.ndarray, h: int) -> tuple[np.ndarray, dict]:
    """Correction of (intercept, coefficients) from the errors ``e`` [n] of the layer before on the columns ``x`` [n, A]; days ascending order not needed.
    ``time`` [n] weight of the day. With several stocks a day the shared shock is taken out by quasi-demeaning, which gives the same GLS."""
    phi = np.column_stack([np.ones(len(x)), x]).astype(float)
    _, at = np.unique(day, return_inverse=True)
    n = np.bincount(at)
    e, info = e.astype(float), {}
    if n.max() > 1:
        own, common = se.variances(torch.as_tensor(e), torch.as_tensor(at), len(n))
        r = 1 - np.sqrt(own / (own + n * common))
        mean = lambda v: np.stack([np.bincount(at, c) for c in v.T], 1) / n[:, None]  # noqa: E731
        phi, e = phi - (r[:, None] * mean(phi))[at], e - (r * mean(e[:, None])[:, 0])[at]
        info = {"own": own, "common": common}
    b, more = adapter(phi, e, time / h)
    return b, info | more
