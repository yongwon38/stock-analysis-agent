"""GL-CHIN for the own future return of Samsung (configs/gl_chin3.yaml): Global -> Sector -> Local.

Global: z = a + sum beta'u + sum_jk u_j' C_jk u_k over ALL pairs of groups, u = trailing means, exact group lasso. Nothing is taken
away from a day: the market series and their products stay. They are equal for all stocks of a day, so their part of X'WX needs one
row per day. Sector and Local: Bayesian regressions on the first principal components of the block outputs of Global.
"""
# REQ: SPEC-§1.2-02, SPEC-§1.2-06, SPEC-§8.1-02 (ended labels only; every statistic from rows before ``stop``)
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from src.tchin.gl.data import Data
from src.tchin.gl.fixed import BLOCK, Windows, scale

# ------------------------------------------------------------------ target


def past_mean(y: np.ndarray, start: np.ndarray, horizons, least: int = 250) -> np.ndarray:
    """[N, H] mean of the stock's own h-day returns that had ended by the row's day; 0 with fewer than ``least``."""
    out = np.zeros(y.shape)
    for a, b in zip(start[:-1], start[1:], strict=True):
        for j, h in enumerate(horizons):
            if b - a <= h:
                continue
            v = y[a : b - h, j]  # the label of row r ends on row r + h
            k, tot = np.cumsum(np.isfinite(v)), np.cumsum(np.nan_to_num(v))
            out[a + h : b, j] = np.where(k >= least, tot / np.maximum(k, 1), 0.0)
    return out


def chained(y: np.ndarray, start: np.ndarray, have, parts) -> np.ndarray:
    """[N] log return over sum(parts) days from the stored horizons ``have``: consecutive pieces of the same stock."""
    out, at, n = np.zeros(len(y)), 0, len(y)
    end = np.repeat(start[1:], np.diff(start))
    for p in parts:
        r = np.arange(n) + at
        ok = r < end
        piece = np.full(n, np.nan)
        piece[ok] = y[r[ok], list(have).index(p)]
        out, at = out + piece, at + p
    return out


# ------------------------------------------------------------------ design


@dataclass
class Own:
    row: np.ndarray      # store rows, in day order
    offset: np.ndarray   # [end + 1]
    own: Tensor          # [n, C, K]
    day: Tensor          # [end, M, K]
    rep: np.ndarray
    mixed: np.ndarray    # pairs with a group of the stock
    market: np.ndarray   # pairs of market series, numbered within the market series
    group: Tensor        # block of each column: own part, then day part
    n_own: int

    @classmethod
    def build(cls, w: Windows, d: Data, rows: np.ndarray, fit: np.ndarray, stop: int, end: int, device) -> Own:
        """``rows`` [N] rows to hold, ``fit`` [N] rows whose days before ``stop`` give the scaling."""
        s = d.store
        row = np.flatnonzero(rows & (s.day < end))
        row = row[np.argsort(s.day[row], kind="stable")]
        c, m, k = w.own.shape[1], w.day.shape[1], w.own.shape[2]
        mixed = np.array([(i, j) for i in range(3) for j in range(i + 1, 3 + m)])
        market = np.array([(i, j) for i in range(m) for j in range(i + 1, m)])
        sizes = [k] * c + [k * k] * len(mixed) + [k] * m + [k * k] * len(market)
        group = torch.as_tensor(np.repeat(np.arange(len(sizes)), sizes), device=device)
        return cls(row, np.searchsorted(s.day[row], np.arange(end + 1)), torch.from_numpy(scale(w.own[row], fit[row] & (s.day[row] < stop))),
                   torch.from_numpy(scale(w.day[:end], np.arange(end) < stop)).to(device), w.rep, mixed, market, group, k * c + k * k * len(mixed))

    def chunks(self, days: np.ndarray, size: int = 60):
        """(positions, number of the day of each position, days) for the days that have rows."""
        days = days[self.offset[days + 1] > self.offset[days]]
        for c in range(0, len(days), size):
            t = days[c : c + size]
            at = np.concatenate([np.arange(self.offset[q], self.offset[q + 1]) for q in t])
            yield at, np.repeat(np.arange(len(t)), self.offset[t + 1] - self.offset[t]), t

    def own_part(self, at: np.ndarray, day: np.ndarray) -> Tensor:
        o = self.own[at].to(self.day.device)
        u = torch.cat([o[:, self.rep], self.day[torch.as_tensor(day, device=o.device)]], 1)
        return torch.cat([o.flatten(1), (u[:, self.mixed[:, 0]].unsqueeze(3) * u[:, self.mixed[:, 1]].unsqueeze(2)).flatten(1)], 1)

    def day_part(self, days: np.ndarray) -> Tensor:
        u = self.day[torch.as_tensor(days, device=self.day.device)]
        return torch.cat([u.flatten(1), (u[:, self.market[:, 0]].unsqueeze(3) * u[:, self.market[:, 1]].unsqueeze(2)).flatten(1)], 1)


def moments(g: Own, y: np.ndarray, days: np.ndarray, lag: int | None = None) -> dict:
    """Centered X'WX, X'Wy, means; ``y`` [rows of g, L] NaN = not used, the same missing rows in all columns. Each day has weight one.
    With ``lag`` also "noise" [A, L]: the long-run variance of the daily scores of each column."""
    xs, vs, sc = [], [], []
    dev, A, Q, L = g.day.device, len(g.group), g.n_own, y.shape[1]
    G = torch.zeros((A, A), device=dev, dtype=torch.float64)
    b, m, my, n = torch.zeros((A, L), device=dev, dtype=torch.float64), torch.zeros(A, device=dev, dtype=torch.float64), torch.zeros(L, device=dev, dtype=torch.float64), 0
    for at, seg, t in g.chunks(days):
        ok = np.isfinite(y[at, 0])
        if not ok.any():
            continue
        at, seg = at[ok], seg[ok]
        used, seg = np.unique(seg, return_inverse=True)
        t = t[used]
        k = np.bincount(seg)
        w = torch.as_tensor(1 / k[seg], device=dev, dtype=torch.float32)[:, None]
        sg = torch.as_tensor(seg, device=dev)
        x, v, z = g.own_part(at, t[seg]), torch.as_tensor(y[at], device=dev, dtype=torch.float32), g.day_part(t)
        mean = lambda q: torch.zeros((len(t), q.shape[1]), device=dev).index_add(0, sg, w * q)  # noqa: E731,B023
        xm, vm = mean(x), mean(v)
        G[:Q, :Q] += (x.T @ (w * x)).double()
        G[:Q, Q:] += (xm.T @ z).double()
        G[Q:, Q:] += (z.T @ z).double()
        b[:Q] += (x.T @ (w * v)).double()
        b[Q:] += (z.T @ vm).double()
        m += torch.cat([xm.sum(0), z.sum(0)]).double()
        my += vm.sum(0).double()
        if lag is not None:
            xs.append(torch.cat([xm, z], 1).cpu())
            vs.append(vm.cpu())
            sc.append(torch.stack([torch.cat([mean(x * v[:, [q]]), z * vm[:, [q]]], 1) for q in range(L)], 2).cpu())
        n += len(t)
    m, my = m / n, my / n
    G[Q:, :Q] = G[:Q, Q:].T
    G /= n
    G -= torch.outer(m, m)
    out = {"G": G, "b": b / n - torch.outer(m, my), "x": m, "y": my, "days": n}
    if lag is not None:
        out["noise"] = long_run_variance(torch.cat(xs), torch.cat(vs), torch.cat(sc), lag, dev)
    return out


def long_run_variance(x: Tensor, v: Tensor, s: Tensor, lag: int, device) -> Tensor:
    """[A, L] Bartlett variance of the daily scores mean((x - mx)(y - my)); ``x`` [T, A] and ``v`` [T, L] day means, ``s`` [T, A, L] of x y."""
    out, T = [], len(x)
    for c in range(0, x.shape[1], 1000):
        a, vv = x[:, c : c + 1000].to(device).double(), v.to(device).double()
        e = s[:, c : c + 1000].to(device).double() - a.mean(0)[None, :, None] * vv[:, None] - a[:, :, None] * vv.mean(0)
        e = e - e.mean(0)
        tot = (e**2).sum(0)
        for k in range(1, min(lag, T - 1) + 1):
            tot += 2 * (1 - k / (lag + 1)) * (e[k:] * e[:-k]).sum(0)
        out.append(tot.clamp(min=0) / T)
    return torch.cat(out)


def block_weights(noise: Tensor, group: Tensor) -> Tensor:
    """[blocks] chance size of the gradient of each block, mean 1; a block without any variation gets the mean."""
    w = torch.zeros(int(group.max()) + 1, device=noise.device, dtype=noise.dtype).index_add(0, group, noise).sqrt()
    mean = w[w > 0].mean()
    return torch.where(w > 1e-6 * mean, w / mean, torch.ones_like(w))


# ------------------------------------------------------------------ group lasso along a path


def norms(x: Tensor, group: Tensor, n: int) -> Tensor:
    return torch.zeros(n, device=x.device, dtype=x.dtype).index_add(0, group, x**2).sqrt()


def solve(G: Tensor, b: Tensor, pen: Tensor, group: Tensor, B: Tensor, iterations: int, tolerance: float) -> tuple[Tensor, float]:
    """``fixed.group_lasso`` for one column, started at ``B``: argmin B'GB - 2 b'B + sum_g pen_g |B_g|."""
    n = int(group.max()) + 1
    v = torch.ones(len(G), device=G.device, dtype=G.dtype)
    for _ in range(100):
        v = G @ v
        v = v / v.norm().clamp(min=1e-30)
    step = 1 / (2.1 * float(v @ (G @ v)) + 1e-12)
    Z, t, gap = B, torch.ones((), device=G.device, dtype=G.dtype), float("inf")
    for i in range(iterations):
        if i % 50 == 0:
            r, nb = 2 * (b - G @ B), norms(B, group, n)
            a = norms(r - B * (pen / nb.clamp(min=1e-30))[group], group, n)
            gap = float(torch.where(nb > 0, a, (norms(r, group, n) - pen).clamp(min=0)).max())
            if gap < tolerance:
                break
        C = Z - step * 2 * (G @ Z - b)
        new = C * (1 - step * pen / norms(C, group, n).clamp(min=1e-30)).clamp(min=0)[group]
        t = torch.where(((Z - new) @ (new - B)) > 0, torch.ones_like(t), t)  # momentum points uphill
        s = (1 + (1 + 4 * t * t).sqrt()) / 2
        Z, B, t = new + (t - 1) / s * (new - B), new, s
    return B, gap


def path(G: Tensor, b: Tensor, group: Tensor, fractions, first: Tensor | None = None, weight: Tensor | None = None,
         iterations: int = 20000, precision: float = 1e-3) -> tuple[Tensor, list[dict]]:
    """([A, F] coefficients, log). Penalties are fractions of the smallest one that gives zero. Only blocks that can matter enter the
    solver, which starts at the solution of the penalty before (or at ``first``); all blocks are checked against the optimality conditions afterwards, so the solution is that of the full problem."""
    n = int(group.max()) + 1
    pen = (torch.bincount(group, minlength=n).to(G.dtype) / BLOCK).sqrt() if weight is None else weight
    top = float((norms(2 * b, group, n) / pen).max())
    B = torch.zeros_like(b) if first is None else first
    on, out, log = norms(B, group, n) > 0, [], []
    for f in fractions:
        lam = f * top
        tolerance = precision * lam  # largest violation of the optimality conditions
        on = on | (norms(2 * (b - G @ B), group, n) > 0.98 * lam * pen)
        for _ in range(50):
            c = torch.nonzero(on[group])[:, 0]
            kept, of = torch.unique(group[c], return_inverse=True)
            x, gap = solve(G[c][:, c], b[c], lam * pen[kept], of, B[c], iterations, tolerance)
            B = torch.zeros_like(b)
            B[c] = x
            missed = (norms(2 * (b - G @ B), group, n) > lam * pen + tolerance) & ~on
            if not missed.any():
                break
            on = on | missed
        else:
            raise RuntimeError("the set of blocks did not settle")
        out.append(B)
        log.append({"penalty": lam, "gap": gap, "blocks": int((norms(B, group, n) > 0).sum())})
    return torch.stack(out, 1), log


@torch.no_grad()
def outputs(g: Own, B: Tensor, a: Tensor, days: np.ndarray, only: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(positions, [rows, F] a + X B) for the rows of ``days``; ``only`` [rows of g] restricts them."""
    pos, out, B, a = [], [], B.float(), a.float()
    for at, seg, t in g.chunks(days):
        if only is not None:
            at, seg = at[only[at]], seg[only[at]]
        if len(at):
            pos.append(at)
            out.append((a + g.own_part(at, t[seg]) @ B[: g.n_own] + (g.day_part(t) @ B[g.n_own :])[torch.as_tensor(seg, device=B.device)]).cpu().numpy())
    return (np.concatenate(pos), np.concatenate(out)) if pos else (np.zeros(0, int), np.zeros((0, B.shape[1])))


@torch.no_grad()
def block_outputs(g: Own, B: Tensor, days: np.ndarray) -> np.ndarray:
    """[rows of g on ``days``, active blocks] what each block adds; ``days`` must be 0 .. end - 1."""
    on = torch.nonzero(B)[:, 0]
    names, of = torch.unique(g.group[on], return_inverse=True)
    q = int((on < g.n_own).sum())
    out = []
    for at, seg, t in g.chunks(days):
        v = torch.zeros((len(at), len(names)), device=B.device)
        v.index_add_(1, of[:q], g.own_part(at, t[seg])[:, on[:q]] * B[on[:q]].float())
        v.index_add_(1, of[q:], (g.day_part(t)[:, on[q:] - g.n_own] * B[on[q:]].float())[torch.as_tensor(seg, device=B.device)])
        out.append(v.cpu().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------------ adapters


def components(c: np.ndarray, fit: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    """[n, 1 + k] intercept and the first ``k`` principal components of ``c``, mean 0 and sd 1 over the weighted ``fit`` rows."""
    p, one = w[fit] / w[fit].sum(), np.ones((len(c), 1))
    m = p @ c[fit]
    x = (c - m).astype(float)
    val, vec = np.linalg.eigh((x[fit] * p[:, None]).T @ x[fit])
    at = np.argsort(-val)[:k]
    at = at[val[at] > 1e-12 * max(val.max(), 1e-300)]
    return np.column_stack([one, x @ vec[:, at] / np.sqrt(val[at])])


def adapter(phi: np.ndarray, e: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, dict]:
    """Posterior mean of b in e = phi b + noise, b ~ N(0, tau^2 I). ``w`` is the information of each row (its sum = effective sample
    size). tau^2 / sigma^2 maximizes the marginal likelihood with sigma^2 profiled out; 0 (no correction) is allowed."""
    A, r = phi.T @ (w[:, None] * phi), phi.T @ (w * e)
    n, ee = w.sum(), float(w @ e**2)
    val, vec = np.linalg.eigh(A)
    val, q = val.clip(0), vec.T @ r
    ratios = np.concatenate([[0.0], np.logspace(-8, 2, 201)])
    s2 = np.array([(ee - (t * q**2 / (1 + t * val)).sum()) / n for t in ratios])
    ml = np.array([-0.5 * (n * np.log(s) + np.log1p(t * val).sum()) for t, s in zip(ratios, s2, strict=True)])
    t = ratios[int(ml.argmax())]
    b = vec @ (t * q / (1 + t * val))
    return b, {"n_effective": float(n), "ratio": float(t), "evidence_gain": float(ml.max() - ml[0]), "norm": float(np.linalg.norm(b))}
