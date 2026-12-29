"""FD-GL-CHIN (configs/fd_gl_chin.yaml): GL-CHIN on the columns of a stock, on its return, on its market residual or on the errors of its own R0,
and coefficients that are shared by group of variables.

Global: f = b + sum beta_j z_j + sum alpha_jk z_j z_k, ridge on beta, L1 on alpha, the loss and solver of chin40.py.
Sector and stock: corrections of (intercept, beta, kept alpha) with one prior variance per group of variables.
"""
# REQ: SPEC-§1.2-02, SPEC-§1.2-06, SPEC-§8.1-02
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from src.tchin.gl import chin40 as ch
from src.tchin.gl import sense as se

# ------------------------------------------------------------------ shrinkage and the market


def shrink(y: np.ndarray, f: np.ndarray) -> float:
    """clip(sum(y f) / sum(f^2), 0, 1) in log returns; 0 without history or with a zero denominator."""
    ok = np.isfinite(y) & np.isfinite(f)
    den = float((f[ok] ** 2).sum())
    return float(np.clip((y[ok] * f[ok]).sum() / den, 0, 1)) if den > 0 else 0.0


def market_curve(x: np.ndarray, z: np.ndarray, masks: dict, q: int, new: np.ndarray, alphas) -> tuple[np.ndarray, np.ndarray]:
    """([search days, 1 + A] squared errors of the past mean and of every alpha, [new, A] forecasts after the second fit); the fit of ``fd.market_ridge``."""
    from src.tchin.ra.shortcuts import standardize

    def fit(part):
        at = np.flatnonzero(masks[part][:, q] & np.isfinite(z))
        s = standardize(x, slice(0, at[-1] + 1))
        a, y = s[at], z[at]
        m, my = a.mean(0), y.mean()
        val, vec = np.linalg.eigh((a - m).T @ (a - m) / len(at))
        p = vec.T @ ((a - m).T @ (y - my) / len(at))
        B = np.column_stack([vec @ (p / (np.maximum(val, 0) + k)) for k in alphas])
        return lambda d: my + (s[d] - m) @ B

    v = np.flatnonzero(masks["search"][:, q] & np.isfinite(z))
    return (z[v, None] - np.column_stack([np.zeros(len(v)), fit("fit")(v)])) ** 2, fit("refit")(new)


# ------------------------------------------------------------------ choice from many completed years


def strength_order(n_l1: int, n_fr: int) -> np.ndarray:
    """Numbers of the penalties (l1 ascending x fraction descending, as chin40.solve flattens them), strongest first: fewest pairs, then the largest ridge."""
    return np.array([i * n_fr + j for j in range(n_fr) for i in reversed(range(n_l1))])


def steady(years: list[np.ndarray], h: int, order: np.ndarray) -> tuple[int, bool]:
    """(penalty, past mean?) from ``years`` of [days, 1 + C] daily errors, column 0 = past mean. Strongest penalty within one standard error of the best one;
    the past mean only if its mean error is smaller than that of this penalty. Without a year: the strongest."""
    if not years:
        return int(order[0]), False
    D = np.concatenate(years)
    m = D[:, 1:]
    d = m - m[:, [int(m.mean(0).argmin())]]
    e, t = d - d.mean(0), len(d)
    v = (e**2).mean(0)
    for j in range(1, min(h, t - 1) + 1):
        v = v + 2 * (1 - j / (h + 1)) * (e[j:] * e[:-j]).sum(0) / t
    near = d.mean(0) <= np.sqrt(np.maximum(v, 0) / t)
    pick = int(next(i for i in order if near[i]))
    return pick, bool(D[:, 0].mean() < m[:, pick].mean())


# ------------------------------------------------------------------ columns


@dataclass
class Layout:
    """Held columns: ``n_main`` main effects, then columns that enter only inside pairs."""
    cols: list[int]
    n_main: int
    pairs: Tensor
    sets: dict[str, Tensor]        # model -> numbers into (held columns, pairs)
    names: list[str]               # of (held columns, pairs)
    group: np.ndarray              # group number of each main effect

    @classmethod
    def build(cls, names: list[str], f4: list[int], market: np.ndarray, shocks: list[str], groups: dict[str, list[str]], device) -> Layout:
        main = [j for j, m in zip(f4, market, strict=True) if not m]
        cols = main + [names.index(f"shock_{s}") for s in shocks]
        n, own = [names[j] for j in cols], len(main)
        tri = torch.triu_indices(own, own, 1)
        more = torch.tensor([[n.index(f"sens_{s}") for s in shocks], [n.index(f"shock_{s}") for s in shocks]])
        pairs = torch.cat([tri, more], 1)
        c, t = len(cols), tri.shape[1]
        at = lambda k: torch.cat([torch.arange(own), torch.arange(c, c + k)]).to(device)  # noqa: E731
        group = np.array([[g for g, v in enumerate(groups.values()) if a in v] for a in n[:own]])
        assert group.shape == (own, 1)
        return cls(cols, own, pairs.to(device), {"M1": at(t), "M2": at(pairs.shape[1])}, n + [f"{n[i]} x {n[j]}" for i, j in pairs.T.tolist()], group[:, 0])


def by_group(G: Tensor, b: Tensor, noise: Tensor, ridge: Tensor, fraction: float) -> Tensor:
    """[A] solution of chin40.solve with one ridge penalty per main effect: ``ridge`` [p]."""
    p = len(ridge)
    s = torch.ones(len(G), dtype=G.dtype, device=G.device)
    s[:p] = (ridge[0] / ridge).sqrt()
    return s * ch.solve(s[:, None] * G * s, s * b, noise, p, [float(ridge[0])], [fraction])[0][:, 0, 0]


# ------------------------------------------------------------------ corrections by group


def posterior(A: Tensor, r: Tensor, t: Tensor) -> Tensor:
    """[k, p] posterior mean of d in e = phi d + noise, d ~ N(0, diag(t)) in units of the noise variance; ``A`` [k, p, p] = phi'W phi, ``r`` [k, p] = phi'W e."""
    s = t.sqrt()
    M = s[:, None] * A * s + torch.eye(len(t), dtype=A.dtype, device=A.device)
    return s * torch.linalg.solve(M, (s * r)[:, :, None])[:, :, 0]


def cross(phi: Tensor, e: Tensor, w: Tensor, unit: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """([k, p, p] phi'W phi, [k, p] phi'W e) of the rows of each unit (stock or sector)."""
    p = phi.shape[1]
    A, r = torch.zeros((k, p, p), dtype=phi.dtype, device=phi.device), torch.zeros((k, p), dtype=phi.dtype, device=phi.device)
    order = unit.argsort(stable=True)
    n = torch.bincount(unit, minlength=k).tolist()
    for i, q in enumerate(order.split(n)):
        if len(q):
            v = phi[q] * w[q, None]
            A[i], r[i] = phi[q].T @ v, v.T @ e[q]
    return A, r


def quasi_demeaned(phi: Tensor, e: Tensor, unit: Tensor, day: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """The step of chin40.correction for sectors: the shock that the stocks of a sector share on a day is taken out by quasi-demeaning."""
    n = int(day.max()) + 1
    key, at = torch.unique(unit * n + day, return_inverse=True)
    count = torch.bincount(at).double()
    r = torch.zeros_like(count)
    for i in range(k):
        q, d = unit == i, key // n == i
        if bool(d.any()) and float(count[d].max()) > 1:
            own, common = se.variances(e[q], day[q], n)
            r[d] = 1 - (own / (own + count[d] * common)).sqrt() if own > 0 else 0.0
    mean = lambda v: torch.zeros((len(key), v.shape[1]), dtype=v.dtype, device=v.device).index_add(0, at, v) / count[:, None]  # noqa: E731
    return phi - (r[:, None] * mean(phi))[at], e - (r * mean(e[:, None])[:, 0])[at]


@dataclass
class Rows:
    """Training rows of the corrections and validation rows of one part."""
    sector: Tensor                 # sector of each row, -1 = none
    stock: Tensor


@dataclass
class State:
    """What the search over the variances needs of one window: training cross products and the validation error as a quadratic form."""
    A_s: Tensor
    r_s: Tensor
    A_i: Tensor                    # stocks of the validation year
    r_i: Tensor
    sec: Tensor                    # sector of these stocks
    H: Tensor
    q: Tensor
    c: float
    group: Tensor                  # group of (intercept, main effects, kept pairs)
    days: int

    def error(self, ts: Tensor, ti: Tensor) -> float:
        s = posterior(self.A_s, self.r_s, ts[self.group])[self.sec]
        if bool((ti > 0).any()):
            s = s + posterior(self.A_i, self.r_i - (self.A_i @ s[:, :, None])[:, :, 0], ti[self.group])
        return self.c - 2 * float((s * self.q).sum()) + float((s * (self.H @ s[:, :, None])[:, :, 0]).sum())


@dataclass
class Search:
    """Coordinate search: ``start`` and ``grid`` per coordinate, values in order from strong to weak; ``error(values)`` is made small."""
    rounds: int
    tried: dict = field(default_factory=dict)

    def run(self, start: list, grids: list, error) -> tuple[list, float]:
        x = list(start)
        best = self.at(x, error)
        for _ in range(self.rounds):
            before = list(x)
            for i, grid in enumerate(grids):
                e = [self.at([*x[:i], v, *x[i + 1 :]], error) for v in grid]
                j = int(np.argmin(e))                                      # the first = the strongest of equal ones
                if e[j] < best - 1e-15 or (e[j] <= best + 1e-15 and grid.index(x[i]) > j):
                    x[i], best = grid[j], e[j]
            if x == before:
                break
        return x, best

    def at(self, x: list, error) -> float:
        k = tuple(x)
        if k not in self.tried:
            self.tried[k] = error(x)
        return self.tried[k]
