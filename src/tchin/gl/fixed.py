"""The common CHIN that starts from fixed time windows (configs/gl_chin2.yaml).

f = sum_c beta_c' u_c + sum_jk u_j' C_jk u_k, minus the mean over the members of the day. Stage 1 fixes u to trailing means and
solves for beta and C exactly (group lasso); stage 2 lets u = trailing means + dW z move for the groups that stage 1 kept.
"""
# REQ: SPEC-§1.2-02, SPEC-§1.2-06 (trailing inputs only; every statistic from the training days)
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from src.tchin.gl.data import Data, trailing
from src.tchin.model.temporal_basis import GroupLayout, TemporalBasis
from src.tchin.models.baselines.base import WINSOR_Q_HI, WINSOR_Q_LO, prepare_X

BLOCK = 36  # coefficients of a pair block; the penalty of a group of size m is l * sqrt(m / BLOCK)


class Windows:
    """Trailing means of all value columns, once for all windows of the test."""

    def __init__(self, d: Data, cfg: dict):
        k, s, v = cfg["windows"], d.store, d.layout.is_value
        self.own_columns = [c for c, q in zip(s.own.columns, v, strict=False) if q]
        turn = lambda a, n: a.reshape(len(a), len(k), n).transpose(0, 2, 1)  # noqa: E731
        self.own = turn(trailing(s.own[self.own_columns].to_numpy(float), s.start, k), len(self.own_columns))
        self.day = turn(trailing(d.day_x.to_numpy(float), np.array([0, len(d.dates)]), k), d.day_x.shape[1])
        rep = [self.own_columns.index(cfg["representative"][g]) for g in d.layout.names[:3]]
        self.rep = np.array(rep)


def scale(x: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Clipped at the training quantiles, training mean 0 and sd 1, missing 0. ``fit`` [n] marks the training rows."""
    a = x[fit]
    lo, hi = np.nanquantile(a[:: max(1, len(a) // 100000)], [WINSOR_Q_LO, WINSOR_Q_HI], axis=0)
    c = np.clip(a, lo, hi)
    m, sd = np.nanmean(c, 0), np.nanstd(c, 0)
    return np.nan_to_num((np.clip(x, lo, hi) - m) / np.where(sd > 1e-8, sd, np.inf)).astype(np.float32)


@dataclass
class Design:
    """Members of the days before ``end`` in day order; statistics from the days before ``stop``."""

    row: np.ndarray        # store rows
    offset: np.ndarray     # [D + 1] rows of day t = offset[t] : offset[t + 1]
    own: Tensor            # [N, C, K]
    day: Tensor            # [D, M, K]
    rep: np.ndarray
    pairs: np.ndarray      # [P, 2] group numbers, the first one is 0, 1 or 2
    group: Tensor          # [A] group of each column of the design
    member: Tensor         # [N] False: a stock that is only forecast; it enters no statistic and no mean of a day

    @classmethod
    def build(cls, w: Windows, d: Data, use: np.ndarray, stop: int, end: int, device, only_forecast: np.ndarray | None = None) -> Design:
        s = d.store
        row = np.flatnonzero((use if only_forecast is None else use | only_forecast) & (s.day < end))
        row = row[np.argsort(s.day[row], kind="stable")]
        offset = np.searchsorted(s.day[row], np.arange(end + 1))
        k, c, p = w.own.shape[2], w.own.shape[1], d.layout.p
        pairs = np.array([(i, j) for i in range(3) for j in range(i + 1, p)])
        group = np.concatenate([np.repeat(np.arange(c), k), c + np.repeat(np.arange(len(pairs)), k * k)])
        own = torch.from_numpy(scale(w.own[row], use[row] & (s.day[row] < stop)))
        day = torch.from_numpy(scale(w.day[:end], np.arange(end) < stop)).to(device)
        return cls(row, offset, own, day, w.rep, pairs, torch.as_tensor(group, device=device), torch.from_numpy(use[row]))

    def days(self, days: np.ndarray) -> tuple[np.ndarray, Tensor]:
        """(positions of the rows of ``days``, the number of each row's day within ``days``)."""
        n = self.offset[days + 1] - self.offset[days]
        at = np.concatenate([np.arange(a, b) for a, b in zip(self.offset[days], self.offset[days + 1], strict=True)])
        return at, torch.as_tensor(np.repeat(np.arange(len(days)), n), device=self.day.device)

    def u(self, at: np.ndarray, seg: Tensor, days: np.ndarray) -> tuple[Tensor, Tensor]:
        """([B, C, K] value columns of the stock, [B, p, K] one column per group)."""
        own = self.own[at].to(self.day.device)
        return own, torch.cat([own[:, self.rep], self.day[torch.as_tensor(days, device=seg.device)][seg]], 1)

    def matrix(self, at, seg, days) -> Tensor:
        own, u = self.u(at, seg, days)
        a, b = u[:, self.pairs[:, 0]], u[:, self.pairs[:, 1]]
        x = torch.cat([own.flatten(1), (a.unsqueeze(3) * b.unsqueeze(2)).flatten(1)], 1)
        return center(x, seg, len(days), self.member[at])


def center(x: Tensor, seg: Tensor, n: int, member: Tensor | None = None) -> Tensor:
    if member is None or bool(member.all()):
        a, of = x, seg
    else:
        a, of = x[member.to(x.device)], seg[member.to(x.device)]
    k = torch.bincount(of, minlength=n).clamp(min=1).to(x.dtype)
    return x - (torch.zeros((n, *x.shape[1:]), device=x.device, dtype=x.dtype).index_add(0, of, a) / k[:, None])[seg]


# ------------------------------------------------------------------ stage 1


def moments(g: Design, y: np.ndarray, days: np.ndarray, chunk: int = 60) -> dict[str, Tensor]:
    """X'WX, X'Wy, y'Wy and the number of labelled days; ``y`` [N, K] has the same missing labels in every column.
    Each day has weight one. Labels are centered over the labelled stocks of the day."""
    dev = g.day.device
    A, K = len(g.group), y.shape[1]
    G, b = torch.zeros((A, A), device=dev, dtype=torch.float64), torch.zeros((A, K), device=dev, dtype=torch.float64)
    yy, n = torch.zeros(K, device=dev, dtype=torch.float64), 0
    days = days[g.offset[days + 1] > g.offset[days]]
    for c in range(0, len(days), chunk):
        t = days[c : c + chunk]
        at, seg = g.days(t)
        ok = np.isfinite(y[at, 0])
        if not ok.any():
            continue
        x = g.matrix(at, seg, t)[torch.as_tensor(ok, device=dev)]
        seg = seg[torch.as_tensor(ok, device=dev)]
        v = center(torch.as_tensor(y[at][ok], device=dev, dtype=torch.float32), seg, len(t))
        k = torch.bincount(seg, minlength=len(t))
        w = (1 / k.clamp(min=1).to(x.dtype))[seg][:, None]
        G += (x.T @ (w * x)).double()
        b += (x.T @ (w * v)).double()
        yy += (w * v**2).sum(0).double()
        n += int((k > 0).sum())
    return {"G": G / n, "b": b / n, "yy": yy / n, "days": n}


def group_lasso(G: Tensor, b: Tensor, lam: Tensor, group: Tensor, iterations: int, tolerance: float) -> tuple[Tensor, float]:
    """argmin B'GB - 2 b'B + sum_g lam sqrt(m_g / BLOCK) |B_g| for every column (FISTA with restart); (B, largest violation of the
    optimality conditions over the penalty scale)."""
    n_g = int(group.max()) + 1
    size = torch.bincount(group, minlength=n_g).to(G.dtype)
    v = torch.ones(len(G), 1, device=G.device, dtype=G.dtype)
    for _ in range(100):
        v = G @ v
        v = v / v.norm().clamp(min=1e-30)
    step = 1 / (2.1 * float((v * (G @ v)).sum()) + 1e-12)
    pen = lam[None, :] * (size / BLOCK).sqrt()[:, None]
    norms = lambda x: torch.zeros((n_g, x.shape[1]), device=G.device, dtype=G.dtype).index_add(0, group, x**2).sqrt()  # noqa: E731
    B = torch.zeros_like(b)
    Z, t, gap = B, 1.0, float("inf")
    for i in range(iterations):
        C = Z - step * 2 * (G @ Z - b)
        nm = norms(C)
        new = C * (1 - step * pen / nm.clamp(min=1e-30)).clamp(min=0)[group]
        if ((Z - new) * (new - B)).sum() > 0:  # momentum points uphill
            t = 1.0
        s = (1 + (1 + 4 * t * t) ** 0.5) / 2
        Z, B, t = new + (t - 1) / s * (new - B), new, s
        if i % 100 == 99:
            gap = violation(G, b, B, pen, group, norms)
            if gap < tolerance:
                break
    return B, gap


def violation(G, b, B, pen, group, norms) -> float:
    grad, nb = 2 * (b - G @ B), norms(B)
    on = nb > 0
    a = norms(grad - B * (pen / nb.clamp(min=1e-30))[group])
    return float(torch.where(on, a, (norms(grad) - pen).clamp(min=0)).max())


def loss(m: dict[str, Tensor], B: Tensor, label: Tensor) -> Tensor:
    return m["yy"][label] - 2 * (B * m["b"][:, label]).sum(0) + (B * (m["G"] @ B)).sum(0)


@torch.no_grad()
def predict(g: Design, B: Tensor, days: np.ndarray, chunk: int = 60) -> np.ndarray:
    """[rows of ``days``, K] in the order of ``g.days(days)``."""
    out, B = [], B.float()
    for c in range(0, len(days), chunk):
        t = days[c : c + chunk]
        at, seg = g.days(t)
        out.append((g.matrix(at, seg, t) @ B).cpu().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------------ stage 2


@dataclass
class Paths:
    """z of T-CHIN for the rows of a ``Design``: value and lag basis, statistics from the training days."""

    own: Tensor            # [N, A, q] on the CPU
    day: Tensor            # [D, M, q]
    feature: Tensor        # [A] own column of each basis column
    own_group: Tensor
    day_group: Tensor

    @classmethod
    @torch.no_grad()
    def build(cls, g: Design, d: Data, stop: int, lookback: int, q: int, d_b: int, device) -> Paths:
        s, k, end = d.store, d.store.own.shape[1], len(g.offset) - 1
        part = lambda a: GroupLayout(d.layout.names, d.layout.feature_group[a], d.layout.is_value[a], (), {})  # noqa: E731
        span = np.flatnonzero(np.isin(s.stock, np.unique(s.stock[g.row])) & (s.day < end))
        pos = np.full(len(s.day), -1)
        pos[span] = np.arange(len(span))
        frame = s.own.iloc[span].reset_index(drop=True)
        known = g.member.numpy() & (s.day[g.row] < stop)
        fit = pos[g.row[known]]
        X = torch.as_tensor(prepare_X(frame, frame.index[np.sort(fit)], list(frame.columns)).to_numpy(np.float32))
        miss = torch.as_tensor(frame.isna().to_numpy(copy=True))
        own = TemporalBasis.fit_values(X, miss, torch.as_tensor(np.sort(fit)), part(slice(k)), lookback, q, d_b)
        for n in ("psi", "column_feature", "v_mean", "v_scale"):
            setattr(own, n, getattr(own, n).to(device))
        own.knots = {j: v.to(device) for j, v in own.knots.items()}
        z = torch.empty((len(g.row), len(own.column_feature), q))
        stock = s.stock[g.row]
        for a in np.unique(stock):
            r = pos[s.start[a] : s.start[a + 1]]
            r = r[r >= 0]
            to = np.flatnonzero(stock == a)
            v = own._convolve(own.day_values(X[r[0] : r[-1] + 1].to(device), miss[r[0] : r[-1] + 1].to(device)))
            z[to] = v[torch.as_tensor(pos[g.row[to]] - r[0], device=device)].cpu()
        n = int((s.day[g.row] < stop).sum())  # rows are in day order
        old = z[:n] if known[:n].all() else z[torch.from_numpy(known)]
        m = old.double().mean(0).float()
        own.column_feature = own.column_feature.cpu()
        sd = own._pooled(((old - m) ** 2).double().mean(0).float()).clamp(min=1e-3)
        lo, hi = (old.amin(0) - m) / sd, (old.amax(0) - m) / sd
        z.sub_(m).div_(sd)
        z = torch.minimum(torch.maximum(z, lo), hi)
        x = prepare_X(d.day_x.iloc[:end], d.day_x.index[:stop], list(d.day_x.columns)).to_numpy(np.float32)
        mk, zd = TemporalBasis.fit(torch.as_tensor(x, device=device), torch.as_tensor(d.day_x.iloc[:end].isna().to_numpy(copy=True), device=device),
                                   torch.arange(stop, device=device), part(slice(k, None)), lookback, q, d_b)
        return cls(z, torch.nan_to_num(zd), own.column_feature.to(device), own.column_group.to(device), mk.column_group.to(device))


class Learned(torch.nn.Module):
    """Stage 2 for one label. ``value``: value-column number of each own basis column, -1 for masks and ages."""

    def __init__(self, g: Design, z: Paths, B: Tensor, value: Tensor):
        super().__init__()
        c, k = g.own.shape[1], g.own.shape[2]
        self.g, self.z = g, z
        B, dev = B.float(), B.device
        main, pair = B[: c * k].reshape(c, k), B[c * k :].reshape(len(g.pairs), k, k)
        self.cols = torch.nonzero(main.abs().sum(1) > 0)[:, 0]
        keep = torch.nonzero(pair.abs().sum((1, 2)) > 0)[:, 0]
        self.pairs = torch.as_tensor(g.pairs, device=dev)[keep]
        self.beta, self.C = torch.nn.Parameter(main[self.cols]), torch.nn.Parameter(pair[keep])
        used = torch.unique(self.pairs)
        self.m_at = torch.nonzero(torch.isin(value, self.cols))[:, 0]
        self.m_to = torch.searchsorted(self.cols, value[self.m_at])
        self.o_at = torch.nonzero(torch.isin(z.own_group, used))[:, 0]
        self.d_at = torch.nonzero(torch.isin(z.day_group, used))[:, 0]
        new = lambda n: torch.nn.Parameter(torch.zeros(n, z.own.shape[2], k, device=dev))  # noqa: E731
        self.Wm, self.Wo, self.Wd = new(len(self.m_at)), new(len(self.o_at)), new(len(self.d_at))
        self.p = 3 + g.day.shape[1]

    def forward(self, days: np.ndarray) -> tuple[Tensor, np.ndarray, Tensor]:
        at, seg = self.g.days(days)
        own, u = self.g.u(at, seg, days)
        t = torch.as_tensor(days, device=seg.device)
        zo = self.z.own[at].to(seg.device)
        f = torch.zeros(len(at), device=seg.device)
        if len(self.cols):
            dm = torch.einsum("baq,aqk->bak", zo[:, self.m_at], self.Wm)
            um = own[:, self.cols].index_add(1, self.m_to, dm)
            f = f + torch.einsum("bck,ck->b", um, self.beta)
        if len(self.pairs):
            u = u.index_add(1, self.z.own_group[self.o_at], torch.einsum("baq,aqk->bak", zo[:, self.o_at], self.Wo))
            shift = torch.einsum("taq,aqk->tak", self.z.day[t][:, self.d_at], self.Wd)
            u = u + torch.zeros(len(days), self.p, u.shape[2], device=u.device).index_add(1, self.z.day_group[self.d_at], shift)[seg]
            f = f + torch.einsum("bpr,prs,bps->b", u[:, self.pairs[:, 0]], self.C, u[:, self.pairs[:, 1]])
        return center(f[:, None], seg, len(days), self.g.member[at])[:, 0], at, seg


def day_loss(f: Tensor, y: Tensor, seg: Tensor, n: int) -> Tensor:
    """[n] mean squared error of each day over its labelled stocks."""
    ok = torch.isfinite(y)
    k = torch.bincount(seg[ok], minlength=n).clamp(min=1)
    return torch.zeros(n, device=f.device).index_add(0, seg[ok], (f - torch.nan_to_num(y))[ok] ** 2) / k


def learn(net: Learned, y: np.ndarray, fit: np.ndarray, search: np.ndarray | None, c: dict, seed: int, steps: int | None = None) -> tuple[int, list[float]]:
    """Trains ``net`` in place; with ``search`` days it keeps the best check and returns (steps, search losses), else runs ``steps``."""
    dev = net.beta.device
    label = torch.as_tensor(y, device=dev, dtype=torch.float32)
    has = np.array([np.isfinite(y[a:b]).any() for a, b in zip(net.g.offset[:-1], net.g.offset[1:], strict=True)])
    fit = fit[has[fit]]
    opt = torch.optim.AdamW([{"params": [net.beta, net.C], "lr": c["lr_coefficient"]},
                             {"params": [net.Wm, net.Wo, net.Wd], "lr": c["lr_projection"]}], weight_decay=0.0)
    n, rng = c["days_per_batch"], np.random.default_rng(seed)
    per = -(-len(fit) // n)
    every, last = max(1, per // c["checks_per_epoch"]), per * c["max_epochs"] if steps is None else steps

    @torch.no_grad()
    def check() -> float:
        t, tot = search[has[search]], 0.0
        for a in range(0, len(t), 60):
            f, at, seg = net(t[a : a + 60])
            tot += float(day_loss(f, label[at], seg, len(t[a : a + 60])).sum())
        return tot / len(t)

    curve = [check()] if search is not None else []
    best, state, bad, order = 0, copy.deepcopy(net.state_dict()), 0, []
    for step in range(1, last + 1):
        if not len(order):
            order = rng.permutation(fit)
        t, order = np.sort(order[:n]), order[n:]
        opt.zero_grad(set_to_none=True)
        f, at, seg = net(t)
        pull = sum((w**2).sum() for w in (net.Wm, net.Wo, net.Wd))
        (day_loss(f, label[at], seg, len(t)).mean() + c["ridge_projection"] * pull).backward()
        opt.step()
        if search is not None and step % every == 0:
            v = check()
            if v < min(curve):
                best, state, bad = step, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
            curve.append(v)
            if bad >= c["patience"]:
                break
    if search is not None:
        net.load_state_dict(state)
    return (best if search is not None else last), curve


@torch.no_grad()
def forecast(net: Learned, days: np.ndarray) -> np.ndarray:
    return np.concatenate([net(days[a : a + 60])[0].cpu().numpy() for a in range(0, len(days), 60)])
