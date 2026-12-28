"""Market and stock parts, the R0 of each stock, and the shrinkage of a pooled residual model (configs/fd_residual.yaml)."""
# REQ: SPEC-§1.2-02, SPEC-§1.2-06, SPEC-§8.1-02
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ KOSPI


def forward_sum(r: np.ndarray, horizons) -> np.ndarray:
    """[n, H] sum of the next h daily log returns; NaN when a day is missing or beyond the end."""
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(r))])
    bad = np.concatenate([[0], np.cumsum(~np.isfinite(r))])
    out = np.full((len(r), len(horizons)), np.nan)
    for j, h in enumerate(horizons):
        t = np.arange(len(r) - h)
        out[t, j] = np.where(bad[t + h + 1] == bad[t + 1], c[t + h + 1] - c[t + 1], np.nan)
    return out


def split(y: np.ndarray, mean: np.ndarray, beta: np.ndarray, ym: np.ndarray, mm: np.ndarray) -> np.ndarray:
    """The stock's own part of its return; mean + beta (ym - mm) + part = y."""
    return (y - mean) - beta[:, None] * (ym - mm)


def join(mean, beta, fm, fu):
    """The return forecast from the two part forecasts, both without their past means."""
    return mean + beta[:, None] * fm + fu


def market_ridge(x: np.ndarray, z: np.ndarray, masks: dict, q: int, new: np.ndarray, alphas) -> tuple[np.ndarray, float]:
    """(forecast of z on the days ``new``, chosen alpha; inf = the past mean). One row per day."""
    from src.tchin.ra.shortcuts import standardize

    def fit(part, alphas):
        at = np.flatnonzero(masks[part][:, q] & np.isfinite(z))
        s = standardize(x, slice(0, at[-1] + 1))
        a, y = s[at], z[at]
        m, my = a.mean(0), y.mean()
        val, vec = np.linalg.eigh((a - m).T @ (a - m) / len(at))
        p = vec.T @ ((a - m).T @ (y - my) / len(at))
        return s, m, my, [vec @ (p / (np.maximum(val, 0) + k)) for k in alphas]

    s, m, my, B = fit("fit", alphas)
    v = np.flatnonzero(masks["search"][:, q] & np.isfinite(z))
    loss = [np.mean((z[v] - my - (s[v] - m) @ b) ** 2) for b in B] + [np.mean(z[v] ** 2)]
    i = int(np.argmin(loss))
    if i == len(alphas):
        return np.zeros(len(new)), np.inf
    s, m, my, B = fit("refit", [alphas[i]])
    return my + (s[new] - m) @ B[0], alphas[i]


# ------------------------------------------------------------------ R0 of each stock


def _one_r0(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from threadpoolctl import threadpool_limits

    from src.tchin.stdf import models as M

    d, x, y, hs = job
    with threadpool_limits(1):
        return np.stack([M.r0(SimpleNamespace(**d), x, y[:, j], h) for j, h in enumerate(hs)], 1)


def r0_grid(n: int, first_test: int, warm: int, step: int, rc: dict) -> dict:
    """What the R0 procedure reads of a data set."""
    first = first_test - warm * step
    return {"n": n, "rc": rc, "first_block": first, "first_test": first_test, "starts": list(range(first, n, step))}


def each_r0(grid: dict, X: list, Y: list, hs, workers: int = 12) -> list[np.ndarray]:
    """[n days, L] R0 forecasts of each stock; NaN where the procedure has no forecast."""
    jobs = [(grid, x, y, hs) for x, y in zip(X, Y, strict=True)]
    if workers <= 1:
        return [_one_r0(j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_one_r0, jobs, chunksize=2))


def r0_inputs(own_ret: np.ndarray, market: dict[str, np.ndarray]) -> np.ndarray:
    """[n, 15] the inputs of R0 with another stock in the place of Samsung; NaN = missing."""
    from src.tchin.ra import shortcuts as sc

    return sc.shortcuts(pd.DataFrame({sc.TARGET: own_ret, **market}), [sc.TARGET, *market]).to_numpy(float)


# ------------------------------------------------------------------ how much of the pooled residual forecast is used


def _days(v: np.ndarray, day: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(day, v, n)


def common_alpha(e: np.ndarray, g: np.ndarray, day: np.ndarray, h: int) -> float:
    """0..1; least squares of e on g with days of weight one, shrunk by the overlap of h-day labels."""
    if not len(e):
        return 0.0
    n = int(day.max()) + 1
    k = np.bincount(day, minlength=n)
    use = k > 0
    eg, gg = _days(e * g, day, n)[use] / k[use], _days(g * g, day, n)[use] / k[use]
    den = gg.sum() + h * gg.mean()
    return float(np.clip(eg.sum() / den, 0, 1)) if den > 0 else 0.0


def stock_alphas(e: np.ndarray, g: np.ndarray, stock: np.ndarray, h: int, common: float, count: int, least: int, spread_of: np.ndarray) -> tuple[np.ndarray, float]:
    """([count] alpha of each stock, spread v). ``spread_of`` [count] stocks whose own alphas give v."""
    n, gg, eg, ee = (np.bincount(stock, w, count) for w in (np.ones(len(e)), g * g, e * g, e * e))
    ok = (n >= least) & (gg > 0)
    own = np.where(ok, eg / np.where(ok, gg, 1), common)
    s2 = np.where(ok, h * np.maximum(ee - own * eg, 0) / np.maximum(n - 1, 1) / np.where(ok, gg, 1), np.inf)
    q = ok & spread_of & np.isfinite(s2) & (s2 > 0)
    if not q.any():
        return np.full(count, common), 0.0
    w = 1 / s2[q]
    v = max(float((w * ((own[q] - common) ** 2 - s2[q])).sum() / w.sum()), 0.0)
    keep = np.where(ok, v / (v + np.where(ok, s2, 1.0)) if v > 0 else 0.0, 0.0)
    return np.clip(common + keep * (own - common), 0, 1), v


# ------------------------------------------------------------------ LightGBM


def boosted(x: np.ndarray, z: np.ndarray, day: np.ndarray, member: np.ndarray, masks: dict, q: int, new: np.ndarray, params: dict, trees, seed: int, threads: int = 16, time_weight=None) -> tuple[np.ndarray, int]:
    """(forecast of the rows ``new``, number of trees). Missing inputs stay missing."""
    import lightgbm as lgb

    def rows(part):
        at = np.flatnonzero(member & masks[part][day, q] & np.isfinite(z))
        w = 1 / np.bincount(day[at], minlength=len(masks[part]))[day[at]]
        if time_weight and part != "search":
            w = w * time_weight(part)[day[at]]
            at, w = at[w > 0], w[w > 0]
        return at, w / w.mean()

    def fit(part, count):
        at, w = rows(part)
        m = lgb.LGBMRegressor(**{**params, "n_estimators": count}, random_state=seed, n_jobs=threads, deterministic=True, force_row_wise=True, verbosity=-1)
        return m.fit(x[at], z[at], sample_weight=w)

    m, (v, w) = fit("fit", max(trees)), rows("search")
    loss = [np.average((z[v] - m.predict(x[v], num_iteration=k)) ** 2, weights=w) for k in trees]
    best = int(trees[int(np.argmin(loss))])
    return fit("refit", best).predict(x[new]), best
