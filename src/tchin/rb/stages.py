"""Stages of RB-HR-CHIN (RB-SPEC §4, §8). Each stage is fitted to the realized residual of the served forecast below it.

E0..E5 use the unchanged R0 procedure of src/tchin/stdf/models.py with more inputs. The later stages use the block walk,
the selection (se1) and the three calibration blocks of src/tchin/hr/core.py. Arrays are [series, days].
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import SplineTransformer

from src.tchin.hr import solvers
from src.tchin.hr.core import (
    Series,
    Setting,
    Stage,
    hac_var_of_mean,
    robust_scale,
    serve,
    train_rows,
)
from src.tchin.hr.neural import fit_predict
from src.tchin.ra.shortcuts import rolling, standardize
from src.tchin.rb import bayes, pairs
from src.tchin.rb.bank import Bank, build, sources
from src.tchin.stdf import models as M
from src.tchin.stdf.data import Data
from src.tchin.stdf.data import load as load_stdf

CONFIG = Path("configs/rb_hr_chin.yaml")
FAMILIES = ("A", "B", "C", "D")
SUBSETS = [q for k in range(5) for q in combinations(FAMILIES, k)]


def load(config: Path = CONFIG) -> Data:
    d = load_stdf()
    own = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    d.cfg = d.cfg | {k: v for k, v in own.items() if k != "base"}
    if own["lookback"] != d.rc["lookback"]:
        raise ValueError("the lookback of R0 is fixed")
    return d


@dataclass
class Fit:
    """D: corrections [settings, series, days] of one stage before calibration."""

    D: np.ndarray
    settings: list[Setting]
    default: int
    coef: dict = field(default_factory=dict)      # block -> [settings, columns, series], target units per standardized column
    var: np.ndarray | None = None                 # coefficient part of the forecast variance
    noise: np.ndarray | None = None               # residual variance


class Kit:
    """Inputs of one data set, cached: the designs do not depend on the label."""

    def __init__(self, d: Data, series: dict | None = None):
        self.d, self.c = d, d.cfg
        self.raw = sources(d) if series is None else series
        self.bank: Bank = build(self.raw, d.cfg, d.starts)
        self.dict = {k: pairs.Dictionary(self.bank.prim, d.cfg["pairs"], k) for k in ("lag", "static", "window")}
        self.nn = pairs.nn_inputs(self.bank.prim, d.cfg["pairs"])
        self.context = np.column_stack([self.bank.prim["vix_level"], self.bank.prim["own_vol"], rolling(self.raw["usd_krw"], 20, "sum", 1)])
        self.product = lru_cache(maxsize=96)(lambda kind, v: self.dict[kind].design(v, self.first))
        self.spline = lru_cache(maxsize=128)(self._spline)

    @property
    def first(self) -> int:
        return self.c["lookback"] - 1

    def x(self, *fams: str, own: bool = True) -> np.ndarray:
        """The 15 inputs of R0 with the listed feature sets beside them."""
        return np.column_stack([*([self.d.x["close"]] if own else []), *(self.bank.x[f] for f in fams)])

    def names(self, *fams: str) -> list[str]:
        return [*self.d.names["close"], *(n for f in fams for n in self.bank.names[f])]

    def _spline(self, fams: tuple, width: int, v: int) -> np.ndarray:
        """Cubic splines of every feature, knots from the rows before v."""
        # REQ: RB-SPEC-§4.2 (small spline mains)
        z = standardize(self.x(*fams), slice(self.first, v))
        parts = []
        for j in range(z.shape[1]):
            st = SplineTransformer(n_knots=width - 2, degree=3, knots="quantile", include_bias=False, extrapolation="constant")
            try:
                st.fit(z[self.first:v, [j]])
                parts.append(st.transform(z[:, [j]]))
            except ValueError:  # an input without variation so far
                parts.append(np.zeros((len(z), width)))
        return np.column_stack(parts)


# ------------------------------------------------------------------ E0 to E5


def linear(kit: Kit, y: np.ndarray, h: int, *fams: str, own: bool = True, raw: bool = False) -> np.ndarray:
    """R0 with the feature sets ``fams`` beside its own inputs: same penalty grid, same selection, same lambda rule."""
    # REQ: RB-SPEC-§8 (E0 to E4: same structure, label, preprocessing and tuning budget)
    return M.r0(kit.d, kit.x(*fams, own=own), y, h, raw)


def accept(d: Data, y: np.ndarray, h: int, lvl: np.ndarray, r0: np.ndarray, cand: dict[str, np.ndarray], alpha: float) -> dict[int, tuple]:
    """Families that enter each block: mean over past blocks of (loss of R0 + family - loss of R0) / loss of the mean, plus
    alpha standard errors, is below zero. Labels that end after the block start are not read."""
    # REQ: RB-SPEC-§8 (E5 by an inner rule), RB-SPEC-§9.1
    out, step = {}, d.cfg["grid"]["step"]
    for v in d.starts:
        got = []
        for f, mu in cand.items():
            q, var = [], []
            for u in range(v - step, d.first_block - 1, -step):
                at = np.arange(u, min(u + step, v - h))
                at = at[np.isfinite(y[at]) & np.isfinite(mu[at]) & np.isfinite(r0[at])]
                if len(at) < min(100, step - h - 50):
                    continue
                diff = ((y - mu)[at] ** 2 - (y - r0)[at] ** 2) / np.mean((y - lvl)[at] ** 2)
                q.append(diff.mean())
                var.append(float(hac_var_of_mean(diff[None], h)[0]))
            if len(q) >= d.cfg["e5"]["min_blocks"] and np.mean(q) + alpha * np.sqrt(sum(var)) / len(q) < 0:
                got.append(f)
        out[v] = tuple(got)
    return out


def by_block(d: Data, pick: Callable[[int], np.ndarray]) -> np.ndarray:
    out = np.full(d.n, np.nan)
    for v in d.starts:
        t = slice(v, v + d.cfg["grid"]["step"])
        out[t] = pick(v)[t]
    return out


def all_subsets(kit: Kit, y: np.ndarray, h: int) -> dict[tuple, np.ndarray]:
    return {q: linear(kit, y, h, *q) for q in SUBSETS}


def e5(kit: Kit, y: np.ndarray, h: int, lvl: np.ndarray, sub: dict[tuple, np.ndarray], alpha: float | None = None) -> tuple[np.ndarray, dict]:
    """(forecast with the accepted families of each block, accepted families)."""
    a = kit.c["e5"]["alpha"] if alpha is None else alpha
    got = accept(kit.d, y, h, lvl, sub[()], {f: sub[(f,)] for f in FAMILIES}, a)
    return by_block(kit.d, lambda v: sub[got[v]]), got


# ------------------------------------------------------------------ residual stages


def scale_fill(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Center and scale on the training rows; a missing value becomes the training mean (no contribution)."""
    m, s = np.nanmean(x[rows], axis=0), np.nanstd(x[rows], axis=0)
    live = s > 1e-8
    return np.nan_to_num(np.where(live, (x - m) / np.where(live, s, 1.0), 0.0), nan=0.0)


def residual_walk(d: Data, y: np.ndarray, h: int, base: np.ndarray, design: Callable[[int], np.ndarray], precisions: list[np.ndarray] | list[float],
                  settings: list[Setting], default: int, weight: np.ndarray | None = None, spread: bool = False) -> Fit:
    """min mean w (e - z b)^2 + b' P b for every P (a number: ridge). e = y - served forecast below, known before the block."""
    # REQ: RB-SPEC-§4.3 (realized out-of-fold residuals), RB-SPEC-§5.1 (R = sigma^2 I or diagonal)
    e, n = y - base, y.shape[1]
    ok = np.isfinite(e).all(0)
    fit = Fit(np.full((len(settings), *y.shape), np.nan), settings, default)
    if spread:
        fit.var, fit.noise = np.full((len(settings), n), np.nan), np.full((len(settings), n), np.nan)
    for v in d.starts:
        rows, out = train_rows(ok, v, h), np.arange(v, min(v + d.cfg["grid"]["step"], n))
        if len(rows) < d.cfg["grid"]["min_rows"]:
            continue
        z = scale_fill(design(v), rows)
        s = np.array([robust_scale(q) for q in e[:, rows]])
        t = (e[:, rows] / s[:, None]).T
        w = None if weight is None else 1 / np.maximum(weight[rows] / np.mean(weight[rows]), 0.1)
        g, c = solvers.gram(z[rows], t, w)
        if np.isscalar(precisions[0]):
            b = solvers.ridge(g, c, precisions)
        else:
            b = np.stack([np.linalg.solve(g + p, c) for p in precisions])
        fit.D[:, :, out] = np.einsum("nq,kqe->ken", z[out], b) * s[:, None]
        fit.coef[v] = b * s
        if spread:
            for k, p in enumerate(precisions):
                p = p * np.eye(len(g)) if np.isscalar(p) else p
                noise = float(np.mean((t[:, 0] - z[rows] @ b[k, :, 0]) ** 2)) * s[0] ** 2
                fit.noise[k, out] = noise
                fit.var[k, out] = np.einsum("nq,qr,nr->n", z[out], np.linalg.inv(g + p), z[out]) * noise / len(rows)
    return fit


def finish(d: Data, name: str, y: np.ndarray, h: int, base: np.ndarray, lvl: np.ndarray, fit: Fit, method: str | None = None) -> Stage:
    """Setting from earlier blocks, lambda in [0, 1] from the three blocks before the test block; 0 returns the base exactly."""
    # REQ: RB-SPEC-§4.3 (lambda_C), RB-SPEC-§9.1
    return serve(name, Series(h, [str(i) for i in range(len(y))], y), base, lvl, fit.D, fit.D, fit.settings, fit.default, d.hr, method)


def product_ridge(kit: Kit, y: np.ndarray, h: int, base: np.ndarray, kind: str = "lag", spread: bool = False) -> Fit:
    """E5-P: ridge on the explicit products."""
    c, q = kit.c["product"], len(kit.dict[kind].names)
    return residual_walk(kit.d, y, h, base, lambda v: kit.product(kind, v), c["alphas"],
                         [Setting(kind, "ridge", a, size=(q, 1, q - 1, -a)) for a in c["alphas"]], c["alphas"].index(c["fixed_alpha"]), spread=spread)


def structured(kit: Kit, y: np.ndarray, h: int, base: np.ndarray, kind: str = "lag", hetero: bool = False, spread: bool = False, isotropic: bool = False) -> Fit:
    """E7-1: prior precision alpha (I + kappa D'D); kappa = 0 is the isotropic prior E7-0."""
    # REQ: RB-SPEC-§5.2, RB-SPEC-§8 (E7-0, E7-1)
    c, dc = kit.c["bayes"], kit.dict[kind]
    grid = [(a, 0.0) for a in kit.c["product"]["alphas"]] if isotropic else [(a, k) for a in c["alphas"] for k in c["kappas"]]
    w = rolling(kit.raw["samsung"], c["vol_days"], "std", 20) ** 2 if hetero else None
    if w is not None:
        w = np.where(np.isfinite(w), w, np.nanmedian(w[: kit.d.first_block]))
    return residual_walk(kit.d, y, h, base, lambda v: kit.product(kind, v), [a * bayes.shape(dc.diff, k) for a, k in grid],
                         [Setting(kind, "gauss", a, k, (len(dc.names), 1, len(dc.names) - 1, -k, -a)) for a, k in grid],
                         grid.index((kit.c["product"]["fixed_alpha"], 0.0 if isotropic else 1.0)), w, spread)


def hierarchy(kit: Kit, y: np.ndarray, h: int, base: np.ndarray, kind: str = "lag") -> tuple[Fit, Fit, list[dict]]:
    """E7-1 with a half-normal scale per pair: (posterior mean, plug-in, diagnostics)."""
    # REQ: RB-SPEC-§5.2
    d, c, dc = kit.d, kit.c["bayes"]["hier"], kit.dict[kind]
    k0, e, log = bayes.shape(dc.diff, c["kappa"]), y - base, []
    fits = [Fit(np.full((1, *y.shape), np.nan), [Setting(kind, m, 1.0, size=(len(dc.names), 1, 0, 0))], 0) for m in ("mcmc", "mode")]
    ok = np.isfinite(e).all(0)
    for v in d.starts:
        rows, out = train_rows(ok, v, h), np.arange(v, min(v + d.cfg["grid"]["step"], d.n))
        if len(rows) < d.cfg["grid"]["min_rows"]:
            continue
        z = scale_fill(kit.product(kind, v), rows)
        coef = np.zeros((2, z.shape[1], len(y)))
        for i, r in enumerate(e):
            s = robust_scale(r[rows])
            p = bayes.hierarchical(z[rows], r[rows] / s, dc.group, k0, c, d.cfg["seed"])
            coef[:, :, i] = p["mean"] * s, p["plug_in"] * s
            log.append({"series": i, "block": v, "rhat": p["rhat"], "accept": p["accept"], "tau": p["tau"], "mean_positive": p["mean_positive"]})
        for f, b in zip(fits, coef, strict=True):
            f.D[0][:, out], f.coef[v] = (z[out] @ b).T, b[None]
    return *fits, log


def mains(kit: Kit, y: np.ndarray, h: int, base: np.ndarray, fams: Callable[[int], tuple]) -> Fit:
    """E6-M: additive splines on the features of the linear stage."""
    c = kit.c["main"]
    parts = [residual_walk(kit.d, y, h, base, lambda v, w=w: kit.spline(fams(v), w, v), c["alphas"],
                           [Setting(f"spline{w}", "ridge", a, size=(w, 1, 0, -a)) for a in c["alphas"]], 1) for w in c["widths"]]
    return Fit(np.concatenate([p.D for p in parts]), [s for p in parts for s in p.settings], c["alphas"].index(1.0))


def network(kit: Kit, y: np.ndarray, h: int, base: np.ndarray, kind: str, fams: Callable[[int], tuple] | None = None) -> Fit:
    """E6 on small networks: additive tanh mains (nam), learned lag weights per pair (lowrank), with a context gate (gated)."""
    # REQ: RB-SPEC-§4.2 (width 4/8 mains; g = tanh(w'c + b)), RB-SPEC-§8 (E6-M, E6-P)
    d, c, e = kit.d, kit.c["neural"], y - base
    widths = c["nam_widths"] if kind == "nam" else c["widths"]
    ss = [Setting(kind, kind, a, size=(w, w, 0, -a), options=(w,)) for w in widths for a in c["l2"]]
    fit, ok, L = Fit(np.full((len(ss), *y.shape), np.nan), ss, 1), np.isfinite(e).all(0), kit.first
    u, pt, _ = kit.nn
    for v in d.starts:
        rows, out = train_rows(ok, v, h), np.arange(v, min(v + d.cfg["grid"]["step"], d.n))
        if len(rows) < d.cfg["grid"]["min_rows"]:
            continue
        x = kit.x(*fams(v)) if kind == "nam" else u.reshape(len(u), -1)
        x = standardize(x, slice(L, v)).reshape(len(u), *(u.shape[1:] if kind != "nam" else (-1,)))
        ctx, s = standardize(kit.context, slice(L, v)), np.array([robust_scale(q) for q in e[:, rows]])
        stop = int(rows[int(len(rows) * (1 - c["early_stop_share"]))])
        for i, w in enumerate(widths):
            f = fit_predict(kind, x, ctx, e / s[:, None], rows, stop, h, out, w, c["l2"], c, d.cfg["seed"], None if kind == "nam" else pt)
            fit.D[i * len(c["l2"]):(i + 1) * len(c["l2"])][:, :, out] = f * s[:, None]
    return fit


def table(d: Data, st: Stage, fit: Fit, **label) -> pd.DataFrame:
    return pd.DataFrame([{**label, "block": v, "setting": str(fit.settings[st.choice[0, i]]) if st.choice[0, i] >= 0 else "", "lambda": st.lam[0, i]}
                         for i, v in enumerate(d.starts)])
