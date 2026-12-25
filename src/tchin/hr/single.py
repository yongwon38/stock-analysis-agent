"""HR-CHIN stages for one stock (HR-SPEC §4, §5, §8, §10).

    H0  historical mean + linear (ridge / elastic net)
    H1  H0 + additive nonlinear mains (spline; H1-nn: small additive network)
    H2  H0 + signed static pairs (ridge; controls: elastic net, group lasso)
    H3  H1 + signed static pairs
    H4  H3 + fixed lag dyads of the pairs (H4-rank: learned projections)
    H5  H4 + regime x main products (H5-gate: contextual gate on the learned pairs)

Every stage is fitted to the realized residual of the served out-of-fold forecast of the stage below it.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from src.tchin.hr import solvers
from src.tchin.hr.core import Series, Setting, Stage, block_level, decay_weights, robust_scale, serve, starts, train_rows
from src.tchin.hr.features import Designs
from src.tchin.hr.neural import fit_predict
from src.tchin.ra.features import anchor
from src.tchin.ra.linear import GRID

BASE = {"H0": None, "H1": "H0", "H1-nn": "H0", "H2": "H0", "H2-enet": "H0", "H2-glasso": "H0", "H3": "H1", "H2-hered": "H0", "H4": "H3", "H4-basis": "H3",
        "H4-rank": "H3", "H5": "H4", "H5-gate": "H4"}


def settings(name: str, cfg: dict) -> tuple[list[Setting], int]:
    """(ten trials, index of the fixed setting). ``size``: (columns, rank, pairs), then stronger penalties are simpler."""
    # REQ: HR-SPEC-§6.1 (equal trial budgets, two axes)
    a, fixed = cfg["l2_grid"], cfg["fixed"]["alpha"]
    size = lambda d, r, q, x: (d, r, q, -x)  # noqa: E731

    def cross(solver: str, axis: list, design: str, dims: dict, **kw) -> list[Setting]:
        return [Setting(design.format(k), solver, x, size=size(*dims[k], x), **kw) for k in axis for x in a]

    b1, b2 = cfg["pair_budget"]
    pair = {b: (b + 2, 1, b) for b in (b1, b2)}
    if name == "H0":
        out = [Setting("linear", g["kind"], g["alpha"], g.get("l1_ratio", 1.0), size(21, 1, 0, g["alpha"])) for g in GRID]
    elif name == "H1":
        out = cross("ridge", cfg["spline_width"], "spline:{}", {w: (35 * w, 1, 0) for w in cfg["spline_width"]})
    elif name == "H1-nn":
        out = [Setting("main", "nam", x * 1e-2, size=size(35 * 3 * w, 1, 0, x), options=(w,)) for w in cfg["spline_width"] for x in a]
    elif name in ("H2", "H3"):
        out = cross("ridge", [b1, b2], "pair:{}", pair)
    elif name in ("H2-enet", "H2-glasso"):  # the l1 scale of the elastic net trials of H0, not the ridge scale
        kind = name.split("-")[1]
        out = [Setting(f"pair:{b}", kind, x, 0.5 if kind == "enet" else 1.0, size(*pair[b], x))
               for b in (b1, b2) for x in (0.003, 0.01, 0.03, 0.06, 0.1)]
        return out, 1
    elif name == "H4":
        out = cross("ridge", cfg["lag_rank"], "lag:{}", {2: (81, 2, 20), 4: (326, 4, 20)})
    elif name == "H4-basis":
        out = cross("ridge", [4, 8], "diag:{}", {r: (20 * r, r, 20) for r in (4, 8)})
    elif name == "H2-hered":  # REQ: HR-SPEC-§5.3 (strong heredity as a comparison only)
        out = cross("heredity", [b1, b2], "pair:{}", pair)
    elif name in ("H4-rank", "H5-gate"):
        kind = "lowrank" if name == "H4-rank" else "gated"
        out = [Setting("lagvars", kind, x * 1e-2, size=size(26 * 4 * r + 20 * r, r, 20, x), options=(r,)) for r in cfg["lag_rank"] for x in a]
    elif name == "H5":
        out = cross("ridge", ["target", "all"], "regime:{}", {"target": (9, 1, 0), "all": (84, 1, 0)})
    else:
        raise KeyError(name)
    alpha = fixed * (1e-2 if out[0].solver in ("nam", "lowrank", "gated") else 1.0)
    return out, next(i for i, s in enumerate(out) if s.solver not in ("enet", "glasso") and np.isclose(s.alpha, alpha))


def linear_target(sr: Series, cfg: dict) -> np.ndarray:
    """y - m_t with the mean known on day t, the training target of the first stage."""
    return np.stack([y - anchor(y, sr.h, cfg["anchor_min_labels"]) for y in sr.y])


def _closed_form(x_all: np.ndarray, groups: np.ndarray, rows: np.ndarray, y: np.ndarray, w: np.ndarray, out: np.ndarray,
                 ss: list[Setting], center: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forecasts [settings, e, out], unpenalized forecasts [e, out], coefficients [settings, d, e] (standardized columns)."""
    x = x_all[rows]
    mean = np.average(x, axis=0, weights=w)
    sd = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    live = sd > 1e-8
    sd = np.where(live, sd, 1.0)
    scale = lambda a: np.where(live, (a - mean) / sd, 0.0) if center else np.where(live, a, 0.0)  # noqa: E731
    g, c = solvers.gram(scale(x), y.T, w)
    ridge = [i for i, s in enumerate(ss) if s.solver == "ridge"]
    b = np.zeros((len(ss), x.shape[1], len(y)))
    if ridge:
        b[ridge] = solvers.ridge(g, c, [ss[i].alpha for i in ridge])
    for i, s in enumerate(ss):
        if s.solver in ("enet", "glasso"):
            b[i] = solvers.proximal(g, c, s.alpha, s.l1_ratio, groups if s.solver == "glasso" else None)
    raw = solvers.ridge(g, c, [1e-6])[0]
    xo = scale(x_all[out])
    return np.einsum("nd,sde->sen", xo, b), (xo @ raw).T, b


def _huber(x_all, groups, rows, y, w, out, ss, center, k: float = 1.345, iters: int = 5):
    """Huber loss by reweighted least squares, per setting and series; k in units of the robust target scale."""
    # REQ: HR-SPEC-§4.2 (MSE is the default, Huber an auxiliary loss)
    both = np.concatenate([rows, out])
    f, raw = np.zeros((len(ss), len(y), len(out))), None
    for i in range(len(y)):
        for j, s in enumerate(ss):
            u = w
            for _ in range(iters):
                g, r, _ = _closed_form(x_all, groups, rows, y[i:i + 1], u, both, [s], center)
                e = np.abs(y[i] - g[0, 0, : len(rows)])
                u = w * np.minimum(1, k / np.maximum(e, 1e-12))
            f[j, i] = g[0, 0, len(rows):]
            raw = np.zeros((len(y), len(out))) if raw is None else raw
            raw[i] = r[0, len(rows):]
    return f, raw


def _heredity(ds: Designs, x_all: np.ndarray, v: int, rows, y, w, out, ss) -> tuple[np.ndarray, np.ndarray]:
    """Ridge on the pairs whose two mains both survive an elastic net on the same residual."""
    u = ds.stage(v)[1][:, :, ds.rep]
    noise = 2 / np.sqrt(len(rows))  # two standard errors of a correlation without signal
    _, _, b = _closed_form(u, np.arange(u.shape[1]), rows, y / y.std(1, keepdims=True), w, out, [Setting("mains", "enet", 2 * noise, 0.5)], True)
    f, raw = np.zeros((len(ss), len(y), len(out))), np.zeros((len(y), len(out)))
    for i in range(len(y)):
        on = b[0, :, i] != 0
        keep = [j for j, (p, q) in enumerate(ds.pairs[: x_all.shape[1] - 2]) if on[p] and on[q]]
        if keep:
            g, r, _ = _closed_form(x_all[:, keep], np.arange(len(keep)), rows, y[i:i + 1], w, out,
                                   [replace(s, solver="ridge") for s in ss], True)
            f[:, i], raw[i] = g[:, 0], r[0]
    return f, raw


def walk(name: str, sr: Series, base: np.ndarray, ds: Designs, cfg: dict, decay: str = "uniform", loss: str = "mse",
         design_of: dict | None = None, only: list[int] | None = None, cost: dict | None = None) -> tuple[np.ndarray, np.ndarray, list[Setting], int]:
    """D [settings, e, n] and the unpenalized D: each block is forecast by a fit on labels that ended before it."""
    # REQ: HR-SPEC-§4.2 (honest expanding cross-fit on realized residuals)
    ss, default = settings(name, cfg)
    if only is not None:
        ss, default = [ss[i] for i in only], 0
    first_stage = name == "H0"
    target = linear_target(sr, cfg) if first_stage else sr.y - base
    e, n = target.shape
    ok = np.isfinite(target)
    ok[:, : ds.inp.lookback - 1] = False
    D, R = np.full((len(ss), e, n), np.nan), np.full((len(ss), e, n), np.nan)
    window = cfg["decay"][decay] if decay == "roll5y" else None
    half = cfg["decay"][decay] if decay.startswith("half") else None
    sets: dict[bytes, list[int]] = {}
    for i in range(e):
        sets.setdefault(ok[i].tobytes(), []).append(i)
    for v in starts(cfg, n):
        out = np.arange(v, min(v + cfg["grid"]["step"], n))
        for members in sets.values():
            rows = train_rows(ok[members[0]], v, sr.h, window)
            if len(rows) < cfg["grid"]["min_rows"]:
                continue
            t0 = time.perf_counter()
            sig = np.array([robust_scale(target[i, rows]) for i in members])
            y = target[members] / sig[:, None]
            w = decay_weights(rows, v, half)
            for key in dict.fromkeys((s.design, s.solver in ("nam", "lowrank", "gated"), s.options) for s in ss):
                at = [i for i, s in enumerate(ss) if (s.design, s.solver in ("nam", "lowrank", "gated"), s.options) == key]
                if key[1]:
                    kind = ss[at[0]].solver
                    u = ds.get("main", v)[0] if kind == "nam" else ds.stage(v)[1]
                    stop = int(rows[int(len(rows) * (1 - cfg["neural"]["early_stop_share"]))])
                    f = fit_predict(kind, u, ds.regime(v), y, rows, stop, sr.h, out, key[2][0], [ss[i].alpha for i in at],
                                    cfg["neural"], cfg["seed"], None if kind == "nam" else np.array(ds.pairs))
                    raw = f[0]  # the weakest penalty stands for the raw fit of a network
                else:
                    x, _, groups = ds.get(key[0], v) if design_of is None else design_of(key[0], v)
                    f, raw = _heredity(ds, x, v, rows, y[:, rows], w, out, [ss[i] for i in at]) if ss[at[0]].solver == "heredity" else (
                        _huber if loss == "huber" else _closed_form)(
                        x, groups, rows, y[:, rows], w, out, [ss[i] for i in at], center=not first_stage)[:2]
                for q, i in enumerate(at):
                    D[np.ix_([i], members, out)] = (f[q] * sig[:, None])[None]
                    R[np.ix_([i], members, out)] = (raw * sig[:, None])[None]
            if cost is not None:
                cost[v] = cost.get(v, 0.0) + time.perf_counter() - t0
    return D, R, ss, default


def run_stage(name: str, sr: Series, lower: Stage | None, ds: Designs, cfg: dict, method: str | None = None,
              decay: str = "uniform", label: str | None = None, loss: str = "mse") -> tuple[Stage, np.ndarray, np.ndarray]:
    """(stage, D, level)"""
    level = block_level(sr.y, sr.h, cfg)
    base = level if lower is None else lower.served
    cost: dict = {}
    D, R, ss, default = walk(name, sr, base, ds, cfg, decay, loss, cost=cost)
    st = serve(label or name, sr, base, level, D, R, ss, default, cfg, method)
    st.extra |= {"settings": ss, "fit_seconds": cost}
    return st, D, level


def reserve(st: Stage, sr: Series, D: np.ndarray, level: np.ndarray, cfg: dict, method: str) -> Stage:
    """The same fits served under another selection rule."""
    ss = st.extra["settings"]
    default = settings(st.name.split("|")[0], cfg)[1]
    out = serve(f"{st.name}|{method}", sr, st.base, level, D, np.broadcast_to(D, D.shape), ss, default, cfg, method)
    out.extra["settings"] = ss
    return out


def fitted(name: str, setting: Setting, sr: Series, i: int, target: np.ndarray, ds: Designs, v: int, cfg: dict,
           decay: str = "uniform") -> tuple[Callable[[np.ndarray], np.ndarray], list[str], np.ndarray]:
    """(design rows -> terms whose sum is the correction, column names, training rows) of one closed-form fit."""
    # REQ: HR-SPEC-§5.4
    ok = np.isfinite(target[i])
    ok[: ds.inp.lookback - 1] = False
    rows = train_rows(ok, v, sr.h, cfg["decay"][decay] if decay == "roll5y" else None)
    w = decay_weights(rows, v, cfg["decay"][decay] if decay.startswith("half") else None)
    x, names, groups = ds.get(setting.design, v)
    s = robust_scale(target[i, rows])
    center = name != "H0"
    _, _, b = _closed_form(x, groups, rows, target[i:i + 1, rows] / s, w, rows[:1], [replace(setting)], center)
    mean = np.average(x[rows], axis=0, weights=w)
    sd = np.sqrt(np.average((x[rows] - mean) ** 2, axis=0, weights=w))
    live = sd > 1e-8

    def terms(x_new: np.ndarray) -> np.ndarray:
        xo = np.where(live, (x_new - mean) / np.where(live, sd, 1), 0) if center else np.where(live, x_new, 0)
        return xo * b[0, :, 0] * s

    return terms, names, rows


def coefficients(name: str, setting: Setting, sr: Series, i: int, target: np.ndarray, ds: Designs, v: int, cfg: dict,
                 rows_out: np.ndarray, decay: str = "uniform") -> tuple[np.ndarray, list[str]]:
    """Terms [rows_out, columns] of one closed-form correction; their sum is the correction."""
    terms, names, _ = fitted(name, setting, sr, i, target, ds, v, cfg, decay)
    return terms(ds.get(setting.design, v)[0][rows_out]), names
