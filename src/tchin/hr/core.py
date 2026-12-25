"""Honest out-of-fold walk of one residual stage (HR-SPEC §4, §6; HR-PAPER §3, §5).

Days are cut into blocks of 250. For every block that starts on day v and every setting, a stage is fitted on labels
that ended before v and forecasts the block: ``D[setting, series, day]``. All later steps only read D:

    outer test [T, T + 250)      setting chosen on blocks whose labels end before T - 750   (selection)
                                 lambda fitted on [T - 750, T), labels ended before T       (calibration)
    served forecast b' = b + lambda d, which is the lower stage of the next stage

so a served forecast of any day uses labels known before its block, and its residual y - b' is an honest
out-of-fold residual for the next stage. lambda = 0 returns the lower stage exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.tchin.evaluation.bootstrap import block_bootstrap_ci

METHODS = ("fixed", "original", "se0", "se1", "one_se")


@dataclass(frozen=True)
class Setting:
    """One trial. ``size`` orders settings from simple to complex: (parameters, rank, pairs, -penalty).

    The spec also names latency and config ID. Settings with equal parameters, rank and pairs share one design and one
    forecast formula, so their latency is equal and never decides; the ID is the position in the list.
    """

    design: str
    solver: str              # ridge | enet | glasso | nam | lowrank | gated
    alpha: float
    l1_ratio: float = 1.0
    size: tuple = (0, 0, 0)
    options: tuple = ()


@dataclass
class Series:
    """Target series that share a horizon. y [e, n]."""

    h: int
    keys: list[str]
    y: np.ndarray


@dataclass
class Stage:
    """Result of one stage for one ``Series``; arrays are [e, n], NaN before the first block."""

    name: str
    base: np.ndarray                  # the lower stage's served forecast
    served: np.ndarray
    d: np.ndarray                     # penalized correction of the chosen setting, before calibration
    d_raw: np.ndarray                 # the same design without penalty
    lam: np.ndarray                   # [e, blocks]
    choice: np.ndarray                # [e, blocks], -1: no forecast
    extra: dict = field(default_factory=dict)


def starts(cfg: dict, n: int) -> list[int]:
    g = cfg["grid"]
    return list(range(g["first_block"], n, g["step"]))


def block_level(y: np.ndarray, h: int, cfg: dict) -> np.ndarray:
    """The benchmark: mean of all labels that ended before the block starts, frozen inside the block."""
    # REQ: HR-SPEC-§3.1 (the existing definition is reproduced and never changed)
    out = np.full_like(y, np.nan)
    for v in starts(cfg, y.shape[1]):
        out[:, v:v + cfg["grid"]["step"]] = np.nanmean(y[:, :v - h], axis=1, keepdims=True)
    return out


def train_rows(ok: np.ndarray, v: int, h: int, window: int | None = None) -> np.ndarray:
    """Usable origins whose label ends before day v."""
    # REQ: HR-SPEC-§3 (label_end <= cutoff)
    first = 0 if window is None else max(0, v - window)
    return first + np.flatnonzero(ok[first:max(first, v - h)])


def decay_weights(rows: np.ndarray, v: int, half_life: float | None) -> np.ndarray:
    """w = 2^(-(trading days before v) / half_life)"""
    # REQ: HR-SPEC-§8
    return np.ones(len(rows)) if half_life is None else 2.0 ** (-(v - 1 - rows) / half_life)


def robust_scale(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


# ------------------------------------------------------------------ selection


def hac_var_of_mean(x: np.ndarray, h: int) -> np.ndarray:
    """Newey-West variance of the row means of x [k, n]."""
    n = x.shape[1]
    lag = min(max(h - 1, int(4 * (n / 100) ** (2 / 9))), n - 1)
    d = x - x.mean(1, keepdims=True)
    v = (d * d).sum(1)
    for j in range(1, lag + 1):
        v += 2 * (1 - j / (lag + 1)) * (d[:, j:] * d[:, :-j]).sum(1)
    return np.maximum(v, 0) / n ** 2


def select(e2: np.ndarray, b2: np.ndarray, h: int, end: int, cfg: dict, method: str, default: int,
           sizes: list[tuple]) -> int:
    """Setting for one series. e2 [settings, n] and b2 [n]: squared errors of the setting and of the mean.

    Only labels that ended before ``end`` are read.
    """
    # REQ: HR-SPEC-§6.1 (q_k, J, one standard error), HR-PAPER-§5
    if method == "fixed":
        return default
    s, first = cfg["selection"], cfg["grid"]["first_block"]
    ok = np.isfinite(b2) & np.isfinite(e2).all(0)
    ok[max(0, end - h):] = False
    if method == "original":  # the earlier rule: the best setting of the last year
        at = np.arange(max(0, end - 250), end)
        at = at[ok[at]]
        return int(e2[:, at].mean(1).argmin()) if len(at) >= 50 else default
    size = s["block_days"][h]
    q, infl = [], []
    for v in range(end - size, first - 1, -size):
        at = v + np.flatnonzero(ok[v:v + size])
        if len(at) < size - h - 50:
            break
        base = b2[at].mean()
        q.append(e2[:, at].mean(1) / base)
        infl.append((e2[:, at], b2[at], base))
    if len(q) < s["min_blocks"]:
        return default
    mean = np.mean(q, axis=0)
    if method in ("se0", "se1"):
        se = np.sqrt(sum(hac_var_of_mean((a - r[:, None] * b) / m, h) for (a, b, m), r in zip(infl, q, strict=True))) / len(q)
        return int((mean + (se if method == "se1" else 0)).argmin())
    if method != "one_se":
        raise ValueError(method)
    best = int(mean.argmin())
    se = np.sqrt(sum(hac_var_of_mean((a - a[best]) / m, h) for a, _, m in infl)) / len(q)
    near = np.flatnonzero(mean - mean[best] <= se)
    return int(min(near, key=lambda i: (*sizes[i], i)))


# ------------------------------------------------------------------ calibration


def shrinkage(e: np.ndarray, d: np.ndarray, eta: float) -> float:
    """argmin over [0, 1] of sum (e - lambda d)^2 + eta lambda^2; no evidence or no correction gives 0."""
    # REQ: HR-SPEC-§4.3, HR-SPEC-§11.3 (fit_incremental_shrinkage)
    keep = np.isfinite(e) & np.isfinite(d)
    e, d = e[keep], d[keep]
    den = float(d @ d) + eta
    return float(np.clip((e @ d) / den, 0.0, 1.0)) if den > 0 else 0.0


def eta_for(d: np.ndarray, h: int) -> float:
    d = d[np.isfinite(d)]
    return float(h * np.mean(d ** 2)) if d.size else 0.0


def grid_eta(e: np.ndarray, d: np.ndarray, h: int, step: int, shares: list[float]) -> float:
    """Control: eta from a fixed grid by held-out blocks of the calibration days.

    Grid: 0, h mean(d^2), share x h mean(e^2) (the target scale) and infinity, which is lambda = 0.
    """
    # REQ: HR-SPEC-§4.3 (fixed eta grid with lambda = 0 among the candidates; penalty on the target scale)
    t, ok = np.arange(len(e)), np.isfinite(e) & np.isfinite(d)
    grid = [np.inf, 0.0, eta_for(d, h), *(s * h * float(np.mean(e[ok] ** 2)) for s in shares)] if ok.any() else [np.inf]
    loss = np.zeros(len(grid))
    for a in range(0, len(e), step):
        held = ok & (t >= a) & (t < a + step)
        rest = ok & ((t + h < a) | (t >= a + step + h))  # no label shared with the held-out block
        for i, eta in enumerate(grid):
            lam = 0.0 if np.isinf(eta) else shrinkage(e[rest], d[rest], eta)
            loss[i] += ((e[held] - lam * d[held]) ** 2).sum()
    return grid[int(loss.argmin())]


def guard(e: np.ndarray, d: np.ndarray, h: int, level: float) -> bool:
    """Control: is the lower block-bootstrap bound of E[e d] above zero?"""
    # REQ: HR-SPEC-§4.3 (a conservative heuristic that may delete weak signals)
    x = (e * d)[np.isfinite(e * d)]
    return bool(len(x) > 0 and np.any(x != 0) and block_bootstrap_ci(x, max(5, h), n_boot=500, alpha=2 * level)[0] > 0)


def serve(name: str, sr: Series, base: np.ndarray, level: np.ndarray, D: np.ndarray, D_raw: np.ndarray,
          settings: list[Setting], default: int, cfg: dict, method: str | None = None) -> Stage:
    """Choose, calibrate and add the correction, block by block."""
    method = method or cfg["selection"]["primary"]
    e, n = sr.y.shape
    vs, step, back = starts(cfg, n), cfg["grid"]["step"], cfg["selection"]["calibration_blocks"] * cfg["grid"]["step"]
    out, d, raw = base.copy(), np.full((e, n), np.nan), np.full((e, n), np.nan)
    lam, choice = np.zeros((e, len(vs))), np.full((e, len(vs)), -1)
    first = np.full(e, n)  # first day whose lambda was estimated; earlier days return the lower stage (warm-up)
    controls = {k: np.zeros((e, len(vs))) for k in ("lam_eta0", "lam_guard", "lam_etagrid")}
    resid = sr.y - base
    b2, sizes = (sr.y - level) ** 2, [s.size for s in settings]
    for i in range(e):
        e2 = (resid[i] - D[:, i]) ** 2
        for k, v in enumerate(vs):
            t = slice(v, v + step)
            if not np.isfinite(D[:, i, t]).all():
                continue
            c = choice[i, k] = select(e2, b2[i], sr.h, v - back, cfg, method, default, sizes)
            d[i, t], raw[i, t] = D[c, i, t], D_raw[c, i, t]
            cal = np.arange(v - back, v - sr.h)
            if v - back < vs[0] or not np.isfinite(D[c, i, v - back:v]).all():
                continue  # fewer than three calibration blocks: the lower stage stays
            first[i] = min(first[i], v)
            err, cor = resid[i, cal], D[c, i, cal]
            lam[i, k] = shrinkage(err, cor, eta_for(cor, sr.h))
            controls["lam_eta0"][i, k] = shrinkage(err, cor, 0.0)
            controls["lam_guard"][i, k] = lam[i, k] if guard(err, cor, sr.h, cfg["calibration"]["guard_level"]) else 0.0
            eta = grid_eta(err, cor, sr.h, step, cfg["calibration"]["target_shares"])
            controls["lam_etagrid"][i, k] = 0.0 if np.isinf(eta) else shrinkage(err, cor, eta)
            if lam[i, k] > 0:
                out[i, t] = base[i, t] + lam[i, k] * D[c, i, t]
    return Stage(name, base, out, d, raw, lam, choice, controls | {"first_calibrated": first})


def best_validation_gain(sr: Series, base: np.ndarray, level: np.ndarray, D: np.ndarray, cfg: dict, tests: list[int]) -> np.ndarray:
    """1 - lowest last-year MSE ratio over the settings: the optimism of picking the best trial, [e, tests]."""
    # REQ: HR-SPEC-§9.2 (best-validation inflation)
    back = cfg["selection"]["calibration_blocks"] * cfg["grid"]["step"]
    out = np.full((len(sr.y), len(tests)), np.nan)
    for i in range(len(sr.y)):
        for k, v in enumerate(tests):
            at = np.arange(v - back - 250, v - back - sr.h)
            at = at[np.isfinite(D[:, i, at]).all(0) & np.isfinite(sr.y[i, at])]
            if len(at) >= 50:
                r = ((sr.y[i, at] - base[i, at] - D[:, i, at]) ** 2).mean(1) / ((sr.y[i, at] - base[i, at]) ** 2).mean()
                out[i, k] = 1 - r.min()
    return out
