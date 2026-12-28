"""Inputs and the two-penalty ridge of DS-GL-CHIN (configs/ds_gl_chin.yaml).

A row is (stock, day). Inputs: the stock's own past, macro and index moves, and the recent correlation of the stock's daily
return with each of these moves. Nothing of another single stock is used.
"""
# REQ: SPEC-§1.2-02, SPEC-§1.2-06, SPEC-§8.1-02
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from src.tchin.models.baselines.base import WINSOR_Q_HI, WINSOR_Q_LO

P = "kr_005930"  # prefix of the stock's OWN columns in the panel, whatever the stock


class Rolling:
    """Sums over the last ``w`` rows of the same stock; rows of a stock are consecutive days."""

    def __init__(self, start: np.ndarray):
        self.first, self.at = np.repeat(start[:-1], np.diff(start)), np.arange(start[-1])

    def sum(self, x: np.ndarray, w: int) -> np.ndarray:
        s = np.concatenate([[0.0], np.cumsum(np.where(np.isfinite(x), x, 0.0), dtype=np.float64)])
        return s[1:] - s[np.maximum(self.at - w + 1, self.first)]

    def mean(self, x: np.ndarray, w: int, share: float = 0.5) -> np.ndarray:
        n = self.sum(np.isfinite(x).astype(float), w)
        return np.where(n >= share * w, self.sum(x, w) / np.maximum(n, 1), np.nan)

    def moments(self, x: np.ndarray, y: np.ndarray, w: int, share: float) -> tuple[np.ndarray, np.ndarray]:
        """(correlation, slope of x on y) over the days on which both exist."""
        ok = np.isfinite(x) & np.isfinite(y)
        a, b = np.where(ok, x, np.nan), np.where(ok, y, np.nan)
        n = self.sum(ok.astype(float), w)
        k = np.maximum(n, 1)
        ma, mb = self.sum(a, w) / k, self.sum(b, w) / k
        va, vb = self.sum(a * a, w) / k - ma**2, self.sum(b * b, w) / k - mb**2
        c = self.sum(a * b, w) / k - ma * mb
        good = (n >= share * w) & (va > 1e-12) & (vb > 1e-12)
        va, vb = np.where(good, va, 1.0), np.where(good, vb, 1.0)
        return np.where(good, np.clip(c / np.sqrt(va * vb), -1, 1), np.nan), np.where(good, c / vb, np.nan)


def largest_fall(p: np.ndarray, start: np.ndarray, w: int) -> np.ndarray:
    """Largest drop of the log price from an earlier high, both within the last ``w`` days."""
    out = np.full(len(p), np.nan)
    for a, b in zip(start[:-1], start[1:], strict=True):
        if b - a >= w:
            v = np.lib.stride_tricks.sliding_window_view(p[a:b], w)
            out[a + w - 1 : b] = (np.maximum.accumulate(v, 1) - v).max(1)
    return out


def own_inputs(own, sd: np.ndarray, start: np.ndarray, roll: Rolling) -> dict[str, np.ndarray]:
    q = {k: own[f"{P}{c}"].to_numpy(float) for k, c in {"r": "_close__ret", "co": "__log_co", "hi": "_high__ret", "lo": "_low__ret", "v": "_volume__dvol"}.items()}
    r = q["r"]
    out = {f"ret{w}": roll.mean(r, w) * np.sqrt(w) / sd for w in (1, 5, 20, 60, 120)}
    out |= {"gap": (r - q["co"]) / sd, "high": q["hi"] / sd, "low": q["lo"] / sd, "volume": q["v"]}
    level = roll.sum(q["v"], len(r))
    out["volume60"] = level - roll.mean(level, 60)
    out |= {f"vol{w}": np.log(np.sqrt(roll.mean(r**2, w)) + 1e-3) for w in (5, 20, 60)}
    price = roll.sum(r, len(r))
    out |= {f"trend{w}": (price - roll.mean(price, w)) / sd for w in (20, 60)}
    out |= {f"down{w}": np.log(np.sqrt(roll.mean(np.where(np.isfinite(r), np.minimum(r, 0), np.nan) ** 2, w)) + 1e-3) for w in (20, 60)}
    out["fall60"] = largest_fall(price, start, 60) / sd
    return out


@dataclass
class Inputs:
    row: np.ndarray            # store rows held, ascending
    x: np.ndarray              # [n, A] raw values, NaN = missing
    name: list[str]
    kind: np.ndarray           # own, macro, index, sense, product
    series: np.ndarray         # series of the column, "" for own
    lag: np.ndarray            # lag of the sensitivity, -1 without one

    def columns(self, kinds, index: bool, lags=None, index_names=()) -> np.ndarray:
        ok = np.isin(self.kind, kinds) & (index | ~np.isin(self.series, index_names))
        return np.flatnonzero(ok & ((self.lag < 0) | np.isin(self.lag, lags)) if lags is not None else ok)


def build(store, day_x, sd: np.ndarray, rows: np.ndarray, c: dict) -> Inputs:
    """``day_x`` [n days] frame with the raw series; ``rows`` [N] rows to keep."""
    roll, at, s, day = Rolling(store.start), np.flatnonzero(rows), c["sensitivity"], store.day
    x, name, kind, series, lags = [], [], [], [], []

    def add(v, n, k, q="", lag=-1):
        x.append(v[at].astype(np.float32)), name.append(n), kind.append(k), series.append(q), lags.append(lag)

    own = own_inputs(store.own, sd, store.start, roll)
    for n, v in own.items():
        add(v, n, "own")
    n_days = len(day_x)
    calendar = Rolling(np.array([0, n_days]))
    r = store.own[f"{P}_close__ret"].to_numpy(float)
    for q, col in {**c["macro"], **c["level"], **c["index"]}.items():
        m, k = day_x[col].to_numpy(float), "index" if q in c["index"] else "macro"
        moves = {w: calendar.mean(m, w)[day] for w in c["move_windows"]}
        for w, v in moves.items():
            add(v, f"{q}_move{w}", k, q)
        if q in c["level"]:
            continue
        late = {g: np.concatenate([np.full(g, np.nan), m[: n_days - g]])[day] for g in {g for _, g in s["correlation"] + s["beta"]}}
        corr = {}
        for w, g in s["correlation"]:
            corr[w, g], beta = roll.moments(r, late[g], w, s["min_share"])
            add(corr[w, g], f"{q}_corr{w}_lag{g}", "sense", q, g)
            if [w, g] in s["beta"]:
                add(beta, f"{q}_beta{w}_lag{g}", "sense", q, g)
        p = c["products"]
        for w, g in p["correlation"]:
            for u in p["move_windows"]:
                add(corr[w, g] * moves[u], f"{q}_corr{w}_lag{g}_x_move{u}", "product", q, g)
        for w, g in p["with_volatility"]:
            add(corr[w, g] * own["vol20"], f"{q}_corr{w}_lag{g}_x_vol20", "product", q, g)
    return Inputs(at, np.column_stack(x), name, np.array(kind), np.array(series), np.array(lags))


# ------------------------------------------------------------------ ridge with two penalties


def scaled(x: Tensor, fit: Tensor, large: int = 1_000_000, block: int = 32) -> Tensor:
    """Winsorized at the training quantiles, mean 0 and sd 1 over the training rows; missing = 0.
    Above ``large`` rows the columns go in blocks, to hold one copy of ``x`` instead of three."""
    # REQ: SPEC-§1.2-06
    if len(x) > large and x.shape[1] > block:
        out = torch.empty_like(x)
        for i in range(0, x.shape[1], block):
            out[:, i : i + block] = scaled(x[:, i : i + block], fit, large, block)
        return out
    f = x[fit]
    s = f[:: max(1, len(f) // 100000)].sort(0).values  # NaN goes last
    n = torch.isfinite(s).sum(0).clamp(min=1)
    pick = lambda q: s.gather(0, ((n - 1) * q).round().long()[None])[0]  # noqa: E731
    lo, hi = pick(WINSOR_Q_LO).nan_to_num(0.0), pick(WINSOR_Q_HI).nan_to_num(0.0)
    f = f.clamp(lo, hi)
    m = f.nanmean(0)
    sd = ((f - m) ** 2).nanmean(0).sqrt()
    out = (x.clamp(lo, hi) - m) / torch.where(sd > 1e-8, sd, torch.inf)
    return out.nan_to_num_(0.0)


def day_means(a: Tensor, w: Tensor, day: Tensor, n: int) -> tuple[Tensor, Tensor]:
    """([n, k] means of the rows of ``a`` by day, [n] weight of the day)."""
    d = torch.zeros(n, dtype=torch.float64, device=a.device).index_add(0, day, w.double())
    s = torch.zeros((n, a.shape[1]), dtype=torch.float64, device=a.device)
    for i in range(0, len(a), 200000):
        s.index_add_(0, day[i : i + 200000], (a[i : i + 200000] * w[i : i + 200000, None]).double())
    return s / d.clamp(min=1e-300)[:, None], d


def omega(own: float, common: float, count: Tensor) -> Tensor:
    """Weight of the day mean of the error when the ``count`` stocks of a day share a shock with variance ``common``."""
    return own / (own + count.double() * common)


def gram(z: Tensor, y: Tensor, w: Tensor, day: Tensor | None = None, om: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Weighted centered (X'X, X'y, mean of x, mean of y); ``w`` sums to one. With ``om`` [n days] the part between days counts om(day) times:
    generalized least squares with a free intercept for errors that share a shock within a day."""
    a = torch.zeros((z.shape[1],) * 2, dtype=torch.float64, device=z.device)
    m, b, my = a[0].clone(), a[0].clone(), (w.double() * y.double()).sum()
    for i in range(0, len(z), 200000):
        q, v = z[i : i + 200000], w[i : i + 200000, None]
        a += (q.T @ (v * q)).double()
        m += (v * q).sum(0).double()
        b += (q.T @ (v[:, 0] * y[i : i + 200000])).double()
    if om is not None:
        zd, d = day_means(z, w, day, len(om))
        yd = day_means(y[:, None], w, day, len(om))[0][:, 0]
        a -= zd.T @ ((d * (1 - om))[:, None] * zd)
        b -= zd.T @ (d * (1 - om) * yd)
        p = d * om
        s, m, my = p.sum(), p @ zd, p @ yd
        return a - torch.outer(m, m) / s, b - m * my / s, m / s, my / s
    return a - torch.outer(m, m), b - m * my, m, my


def solutions(G: Tensor, b: Tensor, base: np.ndarray, new: np.ndarray, alphas, extra) -> list[tuple[float, float, Tensor]]:
    """[(alpha, k, coefficients of all columns)]: penalty alpha on ``base`` and alpha * k on ``new``; k = inf leaves ``new`` out."""
    out = []
    for k in extra if len(new) else [np.inf]:
        c = torch.as_tensor(base if np.isinf(k) else np.concatenate([base, new]), device=G.device)
        s = torch.ones(len(c), dtype=G.dtype, device=G.device)
        if not np.isinf(k):
            s[len(base) :] = 1 / k**0.5
        val, vec = torch.linalg.eigh(s[:, None] * G[c][:, c] * s)
        p = vec.T @ (s * b[c])
        for a in alphas:
            B = torch.zeros(len(G), dtype=G.dtype, device=G.device)
            B[c] = s * (vec @ (p / (val.clamp(min=0) + a)))
            out.append((a, k, B))
    return out


# ------------------------------------------------------------------ the shock that the stocks of a day share


def variances(e: Tensor, day: Tensor, n: int) -> tuple[float, float]:
    """(own, common) variance in e = common(day) + own(stock, day), from the spread within days and the day means; days have weight one."""
    one = torch.ones(len(e), device=e.device)
    m, k = day_means(e[:, None], one, day, n)
    within = day_means((e[:, None] - m[day]) ** 2, one, day, n)[0][:, 0]
    use = k >= 2
    k, m = k[use], m[use, 0]
    own = within[use] * k / (k - 1)
    return float(own.mean()), max(float((m**2 - own / k).mean()), 0.0)


def fold_variances(z: Tensor, y: Tensor, day: Tensor, used: Tensor, base: np.ndarray, purge: int, folds: int, alpha: float, n: int) -> tuple[float, float]:
    """(own, common) from the errors of a plain ridge on ``base`` in blocks 2 .. folds of the ``used`` days, each fitted on labels that ended before its block."""
    # REQ: SPEC-§8.1-01, SPEC-§8.1-02
    days = day[used].unique()
    es, ds = [], []
    for block in list(days.tensor_split(folds))[1:]:
        old, new = used & (day + purge < block[0]), used & (day >= block[0]) & (day <= block[-1])
        if not bool(old.any()):
            continue
        k = torch.bincount(day[old], minlength=n)
        w = torch.where(old, 1 / k.clamp(min=1)[day], 0.0)
        G, b, mx, my = gram(z, y, w / w.sum())
        B = solutions(G, b, base, np.zeros(0, int), [alpha], [np.inf])[0][2]
        at = new.nonzero()[:, 0]
        es.append(y[at].double() - (my + z[at].double() @ B - mx @ B)), ds.append(day[at])
    return variances(torch.cat(es), torch.cat(ds), n)


def day_errors(e: Tensor, day: Tensor, own: float, common: float) -> tuple[Tensor, Tensor]:
    """[days, candidates] plain and adjusted mean squared error of the days."""
    _, at = day.unique(return_inverse=True)
    n = int(at.max()) + 1
    one = torch.ones(len(e), device=e.device)
    plain, k = day_means(e**2, one, at, n)
    return plain, plain - (1 - omega(own, common, k))[:, None] * day_means(e, one, at, n)[0] ** 2


def choose(plain: Tensor, adjusted: Tensor, lag: int) -> int:
    """Smallest adjusted error among the candidates whose plain error is at most one standard error above the smallest plain error."""
    d = plain - plain[:, [int(plain.mean(0).argmin())]]
    e, t = d - d.mean(0), len(d)
    v = (e**2).mean(0)
    for j in range(1, min(lag, t - 1) + 1):
        v = v + 2 * (1 - j / (lag + 1)) * (e[j:] * e[:-j]).sum(0) / t
    near = d.mean(0) <= (v.clamp(min=0) / t).sqrt()
    return int(torch.where(near, adjusted.mean(0), torch.inf).argmin())
