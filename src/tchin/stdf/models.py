"""Forecasts of one target series, block by block. All arrays are full predictions of the target (level included).

Blocks of 250 days as in src/tchin/hr/core.py: a block that starts on day v is forecast from labels that were known
before v. The filters go on inside the block, one matured label at a time.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from src.tchin.hr import solvers
from src.tchin.hr.core import Series, Setting, Stage, block_level, robust_scale, serve, train_rows
from src.tchin.ra import run as rr
from src.tchin.ra.shortcuts import anchor, standardize
from src.tchin.stdf.data import Data, basis, lag_inputs


@dataclass
class Family:
    """Candidate forecasts of one model family for one target. c [settings, n]."""

    name: str
    c: np.ndarray
    settings: list[Setting]
    default: int
    extra: dict | None = None


# ------------------------------------------------------------------ the R0 procedure


class _Inputs:
    """The part of ra.features.Inputs that ``run_linear`` reads, for any input matrix."""

    def __init__(self, x: np.ndarray, lookback: int):
        self.x, self.lookback = x, lookback

    def stage(self, fit_end: int, rs=(), fit_start: int = 0):
        z = standardize(self.x, slice(max(self.lookback - 1, fit_start), fit_end))
        return SimpleNamespace(z=torch.as_tensor(z, dtype=torch.float32))


def r0(d: Data, x: np.ndarray, y: np.ndarray, h: int, raw: bool = False) -> np.ndarray:
    """The unchanged R0 procedure on any inputs and label: penalty on the last 250 training days, lambda on all past
    calibration rows, refit before the block. NaN before the first block with enough labels."""
    # REQ: STDF-SPEC-§3 (Stage 0), STDF-SPEC-§10 (S0~S3)
    inp, task, out = _Inputs(x, d.rc["lookback"]), rr.Task("y", h, y), np.full((2, d.n), np.nan)
    for family in ([v for v in d.starts if v < d.first_test], [v for v in d.starts if v >= d.first_test]):
        parts, begin = [], {}
        for v in family:
            if v - 500 < d.first_block:
                continue
            fold = SimpleNamespace(fold_id=v, train=range(v - 250), search=range(250), confirm=range(min(250, d.n - v)))
            try:
                parts.append(rr.run_linear(inp, [task], fold, d.rc)[0])
                begin[v] = v
            except ValueError:  # fewer than 200 usable rows
                continue
        if parts:
            t = rr.calibrate(pd.concat(parts, ignore_index=True), begin)
            out[:, t["pos"].to_numpy()] = t[["mu", "mu_raw"]].to_numpy().T
    return out if raw else out[0]


def level(d: Data, y: np.ndarray, h: int) -> np.ndarray:
    """Historical mean of labels known before the block."""
    return block_level(y[None], h, d.hr)[0]


def finish(d: Data, fam: Family, y: np.ndarray, h: int, base: np.ndarray, lvl: np.ndarray, method: str | None = None) -> Stage:
    """Select on past blocks, estimate lambda on the three blocks after them, serve b + lambda (candidate - b)."""
    # REQ: STDF-SPEC-§8.1 (final mean), STDF-SPEC-§9.1 (selection and calibration on different past days)
    corr = (fam.c - base)[:, None]
    return serve(fam.name, Series(h, ["y"], y[None]), base[None], lvl[None], corr, corr, fam.settings, fam.default, d.hr, method)


# ------------------------------------------------------------------ ridge walks


def _default(alphas: list[float], fixed: float) -> int:
    return int(np.argmin(np.abs(np.log(np.asarray(alphas)) - np.log(fixed))))


def walk(d: Data, y: np.ndarray, h: int, fits: list, windows: tuple = (None,), coef: dict | None = None) -> np.ndarray:
    """fits: [(raw inputs, solver(gram, cross, sd) -> [k, columns])]. Target y - m_t with m_t known on day t.

    ``coef[part, block]`` receives the coefficients on the standardized inputs and the first training row.
    """
    # REQ: STDF-SPEC-§9.1 (label maturity, preprocessing on the training rows only)
    lvl, L = level(d, y, h), d.cfg["lookback"] - 1
    target = y - anchor(y, h, d.cfg["anchor_min_labels"])
    ok = np.isfinite(target)
    ok[:L] = False
    parts = []
    for part, (x, solve) in enumerate(fits):
        for w in windows:
            f = None
            for v in d.starts:
                rows, out = train_rows(ok, v, h, w), slice(v, v + d.cfg["grid"]["step"])
                if len(rows) < d.cfg["grid"]["min_rows"]:
                    continue
                z = standardize(x, slice(rows[0], v))
                sd = np.nanstd(np.clip(x[rows], *np.nanquantile(x[rows], [0.005, 0.995], axis=0)), axis=0)
                g, c = solvers.gram(z[rows], target[rows][:, None])
                b = solve(g, c[:, 0], np.where(sd > 1e-12, sd, 1.0))
                f = np.full((len(b), d.n), np.nan) if f is None else f
                f[:, out] = lvl[out] + b @ z[out].T
                if coef is not None:
                    coef[part, v] = b, rows[0]
            parts.append(f)
    return np.concatenate(parts)


def ridge_solver(alphas):
    return lambda g, c, sd: solvers.ridge(g, c[:, None], alphas)[:, :, 0]


def ridge(d: Data, x: np.ndarray, y: np.ndarray, h: int, name: str = "ridge") -> Family:
    a = d.cfg["ridge_grid"]
    return Family(name, walk(d, y, h, [(x, ridge_solver(a))]), [Setting("z", "ridge", q, size=(x.shape[1], 1, 0, -q)) for q in a],
                  _default(a, d.cfg["fixed_alpha"]))


# ------------------------------------------------------------------ lags


def lag_matrix(d: Data, names: list[str], b: np.ndarray, series: dict | None = None) -> np.ndarray:
    x = np.column_stack([(series or d.series)[k] for k in names])
    return lag_inputs(x, b).reshape(len(x), -1)


def lag_sets(d: Data) -> list[list[str]]:
    return [d.cfg["lag"]["r0_series"], list(d.series)]


def fixed_lag(d: Data, y: np.ndarray, h: int, b: np.ndarray | None = None, name: str = "L0", series: dict | None = None,
              exact: np.ndarray | None = None) -> Family:
    """L0: the exact shortcuts of R0 plus fixed lag windows of 3 or all series, ridge."""
    # REQ: STDF-SPEC-§5.1, STDF-SPEC-§10 L0
    q, b = d.cfg["lag"], basis(d.cfg["lag"]["bins"]) if b is None else b
    z = d.x["close"] if exact is None else exact
    fits, ss, coef = [], [], {}
    names = [[*d.names["close"], *(f"{j} {k}" for j in s for k in range(len(b)))] for s in lag_sets(d)]
    for s in lag_sets(d):
        x = np.column_stack([z, lag_matrix(d, s, b, series)])
        fits.append((x, ridge_solver(q["alphas"])))
        ss += [Setting(f"lag{len(s)}", "ridge", a, size=(x.shape[1], 1, 0, -a)) for a in q["alphas"]]
    c = walk(d, y, h, fits, coef=coef)
    return Family(name, c, ss, _default(q["alphas"], d.cfg["fixed_alpha"]), {"coef": coef, "x": [x for x, _ in fits], "names": names, "level": level(d, y, h)})


def smooth_penalty(b: np.ndarray, sd: np.ndarray, first: int) -> np.ndarray:
    """a' P a = sum_j |D2 (B a_j)|^2 for coefficients on standardized lag columns after ``first`` other columns."""
    # REQ: STDF-SPEC-§5.1 (Omega)
    K, L = b.shape
    d2 = np.diff(np.eye(L), 2, axis=0) @ (b / np.abs(b).sum(1, keepdims=True)).T
    q, p = d2.T @ d2, np.zeros((len(sd), len(sd)))
    for j in range(first, len(sd), K):
        s = 1 / sd[j:j + K]
        p[j:j + K, j:j + K] = q * np.outer(s, s)
    return p / np.diag(p)[first:].mean()


def low_rank(g: np.ndarray, c: np.ndarray, first: int, k: int, rank: int, alpha: float, iters: int = 60) -> np.ndarray:
    """Lag coefficients A = P Q' (series x lags) of the given rank beside ``first`` free columns.

    min mean (e - x b)^2 + alpha (|free|^2 + |A|^2), alternating exact ridge solutions from the ridge start. The side that
    is held fixed is kept orthonormal, so the penalty is the one of L0 on the coefficients: at full rank this is the ridge.
    (A penalty on P and Q themselves is a nuclear norm; it set A to exactly zero at every alpha of the grid.)
    """
    # REQ: STDF-SPEC-§5.1 (low-rank basis), STDF-SPEC-§10 L1
    p, n = (len(c) - first) // k, len(c)
    start = np.linalg.solve(g + alpha * np.eye(n), c)
    u, s, vt = np.linalg.svd(start[first:].reshape(p, k), full_matrices=False)
    P, Q = u[:, :rank], vt[:rank].T
    out = start
    for _ in range(iters):
        for side in (0, 1):
            T = np.zeros((n, first + rank * (p if side == 0 else k)))
            T[:first, :first] = np.eye(first)
            for r in range(rank):
                if side == 0:
                    T[first:, first + r * p:first + (r + 1) * p] = np.kron(np.eye(p), Q[:, [r]])
                else:
                    T[first:, first + r * k:first + (r + 1) * k] = np.kron(P[:, [r]], np.eye(k))
            t = np.linalg.solve(T.T @ g @ T + alpha * np.eye(T.shape[1]), T.T @ c)
            if side == 0:
                P = np.linalg.qr(t[first:].reshape(rank, p).T)[0]
            else:
                W = t[first:].reshape(rank, k).T
                new = np.concatenate([t[:first], (P @ W.T).ravel()])
                Q = np.linalg.qr(W)[0]
        done = np.abs(new - out).max() < 1e-8
        out = new
        if done:
            break
    return out


def smooth_lag(d: Data, y: np.ndarray, h: int, series: dict | None = None, exact: np.ndarray | None = None) -> Family:
    q, b, z = d.cfg["lag"], basis(d.cfg["lag"]["bins"]), d.x["close"] if exact is None else exact
    x, m = np.column_stack([z, lag_matrix(d, list(d.series), b, series)]), z.shape[1]
    grid = [(a, s) for s in q["smooth"] for a in q["alphas"]]

    def solve(g, c, sd):
        p, i = smooth_penalty(b, sd, m), np.eye(len(c))
        return np.stack([np.linalg.solve(g + a * i + a * s * p, c) for a, s in grid])

    return Family("L1-smooth", walk(d, y, h, [(x, solve)]), [Setting("lag26", "smooth", a, s, (x.shape[1], 1, 0, -s, -a)) for a, s in grid],
                  _default(q["alphas"], d.cfg["fixed_alpha"]))


def low_rank_lag(d: Data, y: np.ndarray, h: int, series: dict | None = None, exact: np.ndarray | None = None) -> Family:
    q, b, z = d.cfg["lag"], basis(d.cfg["lag"]["bins"]), d.x["close"] if exact is None else exact
    x, m = np.column_stack([z, lag_matrix(d, list(d.series), b, series)]), z.shape[1]
    grid = [(a, r) for r in q["ranks"] for a in q["alphas"]]
    solve = lambda g, c, sd: np.stack([low_rank(g, c, m, len(b), r, a) for a, r in grid])  # noqa: E731
    return Family("L1-rank", walk(d, y, h, [(x, solve)]), [Setting("lag26", "lowrank", a, size=(m + r * (26 + len(b)), r, 0, -a)) for a, r in grid],
                  _default(q["alphas"], d.cfg["fixed_alpha"]))


# ------------------------------------------------------------------ drift


def kalman_step(mean, cov, z, actual_residual, phi, process_cov, observation_var):
    """One aligned scalar observation; no smoothing or future inputs."""
    # REQ: STDF-SPEC-§12.3 (the example of the spec, unchanged)
    p = mean.size
    if (mean.shape != (p,) or z.shape != (p,) or
        cov.shape != (p, p) or process_cov.shape != (p, p) or
        observation_var <= 0):
        raise ValueError("Invalid state or observation shapes")
    prior = phi * mean
    p_prior = phi**2 * cov + process_cov
    pz = p_prior @ z
    innov_var = float(z @ pz + observation_var)
    if not np.isfinite(innov_var) or innov_var <= 0:
        raise ValueError("Invalid innovation variance")
    gain = pz / innov_var
    post = prior + gain * (actual_residual - z @ prior)
    # Joseph form expanded for a scalar measurement: O(p^2).
    post_cov = (p_prior - np.outer(gain, pz)
                - np.outer(pz, gain) + innov_var * np.outer(gain, gain))
    return post, (post_cov + post_cov.T) / 2


def filter_block(z: np.ndarray, e: np.ndarray, r: np.ndarray, h: int, first: int, v: int, end: int, phi, q, delta, p0, state=None):
    """Many trials at once: forecasts and state variances of the origins [v, end).

    The label of origin s is known h days later, so the state updated with it is the newest one at origin s + h and is
    carried h steps ahead. Origins come in order, one state step a day; a missing label leaves a pure prediction step.
    z [n, p], e and r [n] (r: observation variance), trials phi, q, delta, p0 [T]. ``state``: two arrays [T, n, p] that
    receive the coefficients used on each origin and their standard deviations.
    """
    # REQ: STDF-SPEC-§7.2 (maturity before every update, prediction step only without a label)
    T, p = len(phi), z.shape[1]
    mean, cov, eye = np.zeros((T, p)), p0[:, None, None] * np.eye(p), np.eye(p)
    mu, var = np.full((T, len(z)), np.nan), np.full((T, len(z)), np.nan)
    f2, qi = (phi ** 2 / delta)[:, None, None], q[:, None, None] * eye
    for s in range(first, end - h):
        mean, cov = phi[:, None] * mean, f2 * cov + qi
        if np.isfinite(e[s]):
            pz = cov @ z[s]
            g = pz / (pz @ z[s] + r[s])[:, None]
            mean = mean + g * (e[s] - mean @ z[s])[:, None]
            cov = cov - g[:, :, None] * pz[:, None, :]
            cov = (cov + cov.transpose(0, 2, 1)) / 2
        o = s + h
        if o >= v:
            ahead = cov
            for _ in range(h):
                ahead = f2 * ahead + qi
            mu[:, o] = (phi ** h) * (mean @ z[o])
            var[:, o] = np.einsum("tij,i,j->t", ahead, z[o], z[o])
            if state is not None:
                state[0][:, o] = (phi ** h)[:, None] * mean
                state[1][:, o] = np.sqrt(np.einsum("tii->ti", ahead))
    return mu, var


def garch_variance(d: Data, y: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """(variance, df) of the label of each origin from GARCH(1,1)-t on the label series itself, and per block
    ``paths[v]``: the variances of all days up to the end of the block under the parameters fitted before v.

    The label of day t - h is the last one known at origin t, so its h-step-ahead forecast is used.
    """
    # REQ: STDF-SPEC-§8.2 (GARCH-t as distribution benchmark and scale, never a training target)
    from arch import arch_model

    out, df, paths = np.full(d.n, np.nan), np.full(d.n, np.nan), {}
    f = lambda a: arch_model(a, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False)  # noqa: E731
    for v in d.starts:
        past = y[: v - h]
        m, s = np.nanmean(past), np.nanstd(past)
        w = np.nan_to_num((y - m) / s)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            par = f(w[: v - h]).fit(disp="off").params
            end = min(v + 250, d.n)
            fc = f(w[: end - h]).fix(par).forecast(horizon=h, start=0, reindex=False).variance.to_numpy()[:, h - 1]
        path = np.full(d.n, np.nan)
        path[h:end] = fc * s * s
        path[:h] = path[h]
        paths[v], out[v:end], df[v:end] = path, path[v:end], max(float(par["nu"]), 2.05)
    return out, df, paths


def drift(d: Data, y: np.ndarray, h: int, x: np.ndarray, paths: dict | None = None) -> dict[str, Family]:
    """K0 and K1 on the same labels: fixed and rolling ridge, discounted RLS, recursive ridge, DLM."""
    # REQ: STDF-SPEC-§7, STDF-SPEC-§10 K0, K1
    c, fixed = d.cfg["drift"], d.cfg["fixed_alpha"]
    out = {"K-fixed": ridge(d, x, y, h, "K-fixed")}
    ro = c["rolling"]
    out["K-roll"] = Family("K-roll", walk(d, y, h, [(x, ridge_solver(ro["alphas"]))], tuple(ro["windows"])),
                           [Setting(f"roll{w}", "ridge", a, size=(x.shape[1], 1, 0, -a)) for w in ro["windows"] for a in ro["alphas"]],
                           _default(ro["alphas"], fixed))
    if h > 2:  # REQ: STDF-SPEC-§7.2 (no filter update with overlapping multi-day labels)
        return out
    rows = {"K-rec": [(1.0, 0.0, 1.0, a, False) for a in d.cfg["ridge_grid"]],
            "K-rls": [(1.0, 0.0, dl, a, False) for dl in c["rls"]["discounts"] for a in c["rls"]["alphas"]],
            "K-dlm": [(f, q, 1.0, a, False) for f, q, a in c["dlm"]]}
    if paths:
        rows["K-dlm-garch"] = [(f, q, 1.0, a, True) for f, q, a in c["dlm"]]
    lvl, L = level(d, y, h), d.cfg["lookback"] - 1
    target = y - anchor(y, h, d.cfg["anchor_min_labels"])
    target[:L] = np.nan
    got = {k: (np.full((len(r), d.n), np.nan), np.full((len(r), d.n), np.nan)) for k, r in rows.items()}
    kept = {k: np.full((2, len(r), d.n, x.shape[1]), np.nan, np.float32) for k, r in rows.items()}
    for v in d.starts:
        tr = train_rows(np.isfinite(target), v, h)
        if len(tr) < d.cfg["grid"]["min_rows"]:
            continue
        z, s, end = standardize(x, slice(L, v)), robust_scale(target[tr]), min(v + 250, d.n)
        flat = np.ones(d.n)
        for garch in (False, True):
            names = [k for k, r in rows.items() if r[0][4] == garch]
            if not names:
                continue
            tab = np.array([q[:4] for k in names for q in rows[k]])
            p0 = 1 / (tab[:, 3] * len(tr))  # REQ: STDF-SPEC-§7.1 (P0 is the ridge prior)
            r = paths[v] / np.mean(paths[v][tr]) if garch else flat
            state = np.full((2, len(tab), d.n, x.shape[1]), np.nan)
            mu, var = filter_block(z, target / s, r, h, L, v, end, tab[:, 0], tab[:, 1] * p0, tab[:, 2], p0, state)
            at = 0
            for k in names:
                m = len(rows[k])
                got[k][0][:, v:end] = lvl[v:end] + s * mu[at:at + m, v:end]
                got[k][1][:, v:end] = s * s * var[at:at + m, v:end]
                kept[k][:, :, v:end] = s * state[:, at:at + m, v:end]
                at += m
    for k, (mu, var) in got.items():
        ss = [Setting(k, "filter", q[3], size=(x.shape[1], 1, 0, q[2] if k == "K-rls" else -q[1], -q[3])) for q in rows[k]]
        out[k] = Family(k, mu, ss, _default([q[3] for q in rows[k]], fixed), {"state_var": var, "trials": rows[k], "state": kept[k][0], "state_sd": kept[k][1]})
    return out

