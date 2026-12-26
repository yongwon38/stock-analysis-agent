"""E7-2: products of the other 49 stocks as the prior of Samsung (RB-SPEC §5.3). Samsung is never among its own sources."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.tchin.hr.core import Setting, robust_scale, train_rows
from src.tchin.ra.shortcuts import rolling
from src.tchin.rb.bank import corr
from src.tchin.rb.pairs import Dictionary
from src.tchin.rb.stages import Fit, Kit, scale_fill
from src.tchin.stdf import models as M
from src.tchin.stdf import panel as P


def own_inputs(kit: Kit, r: np.ndarray) -> dict[str, np.ndarray]:
    """The inputs of the dictionary with one stock in the place of Samsung."""
    s, q = kit.raw, kit.c["bank"]["corr"]
    vol = np.log(np.maximum(rolling(r, 20, "std", 15), 1e-4))
    return kit.bank.prim | {
        "samsung": r, "rel_ss_kospi": r - s["kospi"], "own_vol": vol, "own_dvol": vol - np.log(np.maximum(rolling(r, 60, "std", 45), 1e-4)),
        "drho_ss_sox": corr(r, s["sox"], q["short"], q["min_short"]) - corr(r, s["sox"], q["long"], q["min_long"])}


def posterior_from_sources(g0, c0, g1, c1, n1: int, alpha: float, own: float, discount: float, centered: bool = True) -> np.ndarray:
    """Target coefficients with the prior N(source mean, discount x source covariance + own / (alpha n) I).

    g, c are sums over rows (in units of the noise variance): 0 target, 1 sources with every day of weight one.
    """
    # REQ: RB-SPEC-§5.3 (discounted covariance, zero-centered control, no row used twice)
    eye = np.eye(len(c0))
    cov = np.linalg.inv(g1 + alpha * n1 * eye)
    p = np.linalg.inv(discount * cov + own / (alpha * n1) * eye)
    return np.linalg.solve(g0 + p, c0 + (p @ (cov @ c1) if centered else 0.0))


def fit(kit: Kit, y_target: np.ndarray, base_target: np.ndarray) -> tuple[dict[str, Fit], dict]:
    """Samsung corrections for own-data-only, pooled, hierarchical and zero-centered priors on one common dictionary."""
    d, c, step = kit.d, kit.c["transfer"], kit.d.cfg["grid"]["step"]
    p = P.load(d, d.cfg["panel"]["primary_size"])
    member = p.rank <= d.cfg["panel"]["primary_size"]
    A, y = len(p.symbols), p.y["CC"]
    dc = [Dictionary(own_inputs(kit, r), d.cfg["pairs"], drop=("hynix", "rel_ss_skh")) for r in p.ret_sd_obs]
    base = np.stack([base_target if i == 0 else M.r0(d, p.raw[i], y[i], 1) for i in range(A)])
    e = np.where(member, y - base, np.nan)
    e[0] = y_target - base_target
    grid = [(a, o) for a in c["alphas"] for o in c["own"]]
    one = [a for a, _ in grid[::len(c["own"])]]
    names = {"E7-2-own": [Setting("own", "ridge", a, size=(1, 1, 0, -a)) for a in one],
             "E7-2-pooled": [Setting("pooled", "ridge", a, size=(1, 1, 0, -a)) for a in one],
             "E7-2": [Setting("hier", "gauss", a, o, (2, 1, 0, -a)) for a, o in grid],
             "E7-2-zero": [Setting("zero", "gauss", a, o, (2, 1, 0, -a)) for a, o in grid]}
    out = {k: Fit(np.full((len(s), 1, d.n), np.nan), s, 1 if len(s) == len(one) else len(c["own"])) for k, s in names.items()}
    pooled = np.full((A, d.n), np.nan)  # correction of every stock from the pooled fit at the middle penalty, sources only
    for v in d.starts:
        t = np.arange(v, min(v + step, d.n))
        rows = [train_rows(np.isfinite(q), v, 1) for q in e]
        if len(rows[0]) < d.cfg["grid"]["min_rows"]:
            continue
        use = [i for i in range(A) if len(rows[i]) >= d.cfg["grid"]["min_rows"]]
        count = np.zeros(d.n)
        for i in use[1:]:
            count[rows[i]] += 1
        g, b, z_out, s = [0.0, 0.0], [0.0, 0.0], {}, {}
        for i in use:
            z, s[i] = scale_fill(dc[i].design(v), rows[i]), robust_scale(e[i, rows[i]])
            w = np.ones(len(rows[i])) if i == 0 else 1 / count[rows[i]]  # REQ: RB-SPEC-§5.3 (a day is one observation, not N)
            zi, k = z[rows[i]], min(i, 1)
            g[k] = g[k] + zi.T @ (w[:, None] * zi)
            b[k] = b[k] + zi.T @ (w * e[i, rows[i]] / s[i])
            z_out[i] = z[t]
        n0, n1, eye = len(rows[0]), int((count > 0).sum()), np.eye(len(b[0]))
        coef = {"E7-2-own": [np.linalg.solve(g[0] + a * n0 * eye, b[0]) for a in one],
                "E7-2-pooled": [np.linalg.solve(g[1] + a * n1 * eye, b[1]) for a in one],
                "E7-2": [posterior_from_sources(g[0], b[0], g[1], b[1], n1, a, o, c["discount"]) for a, o in grid],
                "E7-2-zero": [posterior_from_sources(g[0], b[0], g[1], b[1], n1, a, o, c["discount"], False) for a, o in grid]}
        for k, q in coef.items():
            out[k].D[:, 0, t] = np.stack(q) @ z_out[0].T * s[0]
            out[k].coef[v] = np.stack(q)[:, :, None] * s[0]
        for i in use[1:]:
            pooled[i, t] = z_out[i] @ coef["E7-2-pooled"][1] * s[i]
    see = np.isfinite(pooled) & np.isfinite(e)
    see[:, : d.first_test] = False
    mse = [P.day_mean((e - q) ** 2, see)[d.first_test:] for q in (0 * pooled, pooled)]
    return out, {"stocks": A, "products": len(dc[0].names) - 1, "members_r2_added_by_pooled": float(1 - np.nansum(mse[1]) / np.nansum(mse[0])),
                 "daily": pd.DataFrame({"base": mse[0], "pooled": mse[1]}, index=d.dates[d.first_test:])}
