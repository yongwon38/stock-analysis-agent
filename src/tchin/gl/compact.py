"""The few derived inputs of configs/fd_compact.yaml. Every value of day t uses days up to t only."""
# REQ: SPEC-§1.2-02, SPEC-§1.2-06
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.tchin.gl.sense import Rolling

CLIP = 5.0


def against_past(x: np.ndarray, days: int, least: int) -> np.ndarray:
    """[n, k] (value - mean) / sd, both over the ``days`` days BEFORE the day, clipped."""
    f = pd.DataFrame(x)
    r = f.rolling(days, min_periods=least)
    sd = r.std().shift(1)
    return np.clip(((f - r.mean().shift(1)) / sd.where(sd > 1e-10)).to_numpy(), -CLIP, CLIP)


def group_mean(x: np.ndarray, members: list[list[int]]) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # a day without any member stays missing
        return np.column_stack([np.nanmean(x[:, m], 1) for m in members])


def day_inputs(m: np.ndarray, members: list[list[int]]) -> dict[str, np.ndarray]:
    """{factor, shock, level, level_x_shock: [n, groups]} from the daily changes ``m`` [n, series]."""
    shock = group_mean(against_past(m, 60, 40), members)
    level = group_mean(against_past(np.where(np.isfinite(m), np.nancumsum(m, 0), np.nan), 252, 126), members)
    before = np.vstack([np.full((1, level.shape[1]), np.nan), level[:-1]])
    factor = pd.DataFrame(shock).rolling(20, min_periods=10).mean().to_numpy() * np.sqrt(20)
    return {"factor": np.clip(factor, -CLIP, CLIP), "shock": shock, "level": level, "level_x_shock": before * shock}


def expected(r: np.ndarray, m: np.ndarray, days: int = 250, least: int = 125, penalty: float = 0.1) -> np.ndarray:
    """[T] return of each day that the changes ``m`` [T, p] of that day suggest, with sensitivities from the ``days`` days before it.
    A missing change counts as no change."""
    x, ok = np.where(np.isfinite(m), m, 0.0), np.isfinite(r)
    y, w = np.where(ok, r, 0.0), ok.astype(float)

    def past(v):                                             # sum over the days t-days .. t-1
        c = np.concatenate([np.zeros((1, *v.shape[1:])), np.cumsum(v, 0)])
        t = np.arange(len(v))
        return c[t] - c[np.maximum(t - days, 0)]

    n = past(w)
    k = np.maximum(n, 1)
    mx, my = past(x * w[:, None]) / k[:, None], past(y) / k
    S = past(x[:, :, None] * x[:, None, :] * w[:, None, None]) / k[:, None, None] - mx[:, :, None] * mx[:, None, :]
    c = past(x * y[:, None]) / k[:, None] - mx * my[:, None]
    v = np.einsum("tii->ti", S)
    good = v > 1e-14
    s = np.where(good, 1 / np.sqrt(np.where(good, v, 1.0)), 0.0)
    use = n >= least
    out = np.full(len(r), np.nan)
    A = S[use] * s[use][:, :, None] * s[use][:, None, :] + penalty * np.eye(x.shape[1])
    b = np.linalg.solve(A, (c[use] * s[use])[:, :, None])[:, :, 0] * s[use]
    out[use] = my[use] + ((x[use] - mx[use]) * b).sum(1)
    return out


def response_gap(r: np.ndarray, m: np.ndarray, sd: np.ndarray, start: np.ndarray, windows=(1, 5, 20)) -> np.ndarray:
    """[N, windows] sum of (expected - actual) over the last k days / (past daily sd x sqrt(k)); ``m`` [N, p] changes on the day of the row."""
    e = np.concatenate([expected(r[a:b], m[a:b]) for a, b in zip(start[:-1], start[1:], strict=True)])
    roll = Rolling(start)
    return np.column_stack([np.clip(roll.mean(e - r, k) * np.sqrt(k) / sd, -CLIP, CLIP) for k in windows])
