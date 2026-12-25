"""Multi-asset partial pooling (HR-SPEC §7, HR-PAPER §6).

    python -m src.tchin.hr.panel --synthetic     planted common / stock-specific signals
    python -m src.tchin.hr.panel                 realized returns, development windows

    P0-S  ridge on Samsung rows only, the same columns       P0-A  pooled ridge       P0-M  pooled, one stock a day
    P0-N  P0-B + pooled spline mains (--mains)       P1-H3 P0-N + signed pairs with e_i (--mains)
    P0-B  common ridge + shrunken stock deviations           P1    P0-B + signed pairs with e_i

Universe: KOSPI members by past-only traded value per year, delisted names included until their last trade
(src/tchin/data/panel_dataset.py). Every stock is split at the same day. Each day has weight one however many stocks it
has. A label of a delisted stock that ends after its last trade is the return to that trade. e_i is the liquidity rank of the year, known before the year starts; the industry code of the source is today's and
is therefore not used.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import SplineTransformer

from src.tchin.hr import solvers
from src.tchin.hr.core import Setting, decay_weights, eta_for, robust_scale, select, starts
from src.tchin.hr.features import LINEAR_ROLES, Designs
from src.tchin.ra import run as rr
from src.tchin.ra.features import MARKET, SECTOR, TARGET, anchor, shortcuts, standardize

CONFIG, OUT = Path("configs/hr_chin.yaml"), Path("experiments/hr_chin_panel")
ETF = Path("data/clean/etf_v1/own.parquet")  # src/tchin/hr/etf.py
SAMSUNG = "005930"
OWN_COLS = 9   # the first columns of ``shortcuts`` are the stock's own returns and volatilities
MIN_LABELS = 250


@dataclass
class Panel:
    symbols: list[str]
    raw: np.ndarray        # [A, n, Z] shortcuts in raw units, then missing / age
    ret_sd_obs: np.ndarray  # [A, n] own returns, NaN when missing
    y: dict[int, np.ndarray]  # h -> [A, n]
    rank: np.ndarray       # [A, n] rank among trainable stocks (0 = Samsung), inf outside the panel
    unseen: np.ndarray     # [A, n] a stock never trained on, among the 100 most traded
    names: list[str]
    etf: np.ndarray | None = None  # [A] a fund, not a stock


def fill_to_last_trade(y: np.ndarray, ret: np.ndarray, h: int) -> np.ndarray:
    """Labels of a delisted stock whose horizon ends after its last trade: the return to that trade, nothing after it.

    Without them a row is usable only if the stock is still traded h days later, which drops the losses of delisting.
    The label still ends on day t + h for every purge.
    """
    # REQ: HR-SPEC-§7.2 (delisting returns), SPEC-§1.2-07
    seen = np.flatnonzero(np.isfinite(ret))
    if not len(seen) or seen[-1] == len(ret) - 1:
        return y
    last, c, t = seen[-1], np.nancumsum(ret), np.arange(len(ret))
    at = ~np.isfinite(y) & np.isfinite(ret) & (t < last) & (t + h > last) & (t + h < len(ret))
    return np.where(at, c[last] - c, y)


def load(ctx, ds: Designs, max_rank: int, root: Path = Path("data/clean/panel_v1"), gone: frozenset = frozenset(),
         etf: Path | None = None) -> Panel:
    own = pd.read_parquet(root / "own.parquet")
    ranks = pd.read_parquet(root / "ranks.parquet")
    days = pd.DatetimeIndex(ctx.dates)
    keep = ranks[(ranks["rank_train"] <= max_rank) | ranks["rank_train"].isna()]
    symbols = [SAMSUNG, *sorted(set(keep["symbol"]) - {SAMSUNG})]
    funds: list[str] = []
    if etf is not None:  # REQ: HR-SPEC-§7 (stocks and ETFs as targets)
        more = pd.read_parquet(etf)
        funds = sorted(set(more["symbol"]))
        own, symbols = pd.concat([own, more], ignore_index=True), [*symbols, *funds]
    n, years = len(days), days.year.to_numpy()
    own = own[own["symbol"].isin(symbols) & (own["trade_date"] <= days[-1])]
    parts = dict(tuple(own.groupby("symbol")))
    raw, ret, rank, unseen = [], [], np.full((len(symbols), n), np.inf), np.zeros((len(symbols), n), bool)
    y = {h: np.full((len(symbols), n), np.nan) for h in ctx.horizons}
    shared = ctx.frame[[c for c in (SECTOR, SECTOR + "__mask", MARKET, MARKET + "__mask") if c in ctx.frame]].reset_index(drop=True)
    st = [ds.at[g] for g in LINEAR_ROLES[1:]]
    for i, s in enumerate(symbols):
        f = parts[s].set_index("trade_date").reindex(days).reset_index(drop=True)
        f[TARGET + "__mask"] = f[TARGET + "__mask"].fillna(1)
        z = shortcuts(pd.concat([f[[TARGET, TARGET + "__mask"]], shared], axis=1), [TARGET, TARGET + "__mask", *shared])
        lost = (f[TARGET + "__mask"] > 0) | f[TARGET].isna()
        age = f["kr_005930_close__age"].fillna(ds.inp.lookback)
        raw.append(np.column_stack([z, lost.rolling(5, min_periods=1).mean(), ds.miss5[:, st], age, ds.age[:, st]]))
        ret.append(f[TARGET].where(~lost).to_numpy(float))
        for h in ctx.horizons:
            y[h][i] = f[f"y_h{h}"]
            if s in gone:
                y[h][i] = fill_to_last_trade(y[h][i], ret[-1], h)
        started = np.cumsum(~lost.to_numpy()) >= ds.inp.lookback - 1
        if s in funds:  # a member from its first full window on, in the middle of the liquidity scale (e = 0)
            rank[i, started & (years >= ranks["year"].min())] = max_rank / 2
        for r in ranks[ranks["symbol"] == s].itertuples():
            at = (years == r.year) & started
            if np.isnan(r.rank_train):
                unseen[i, at] = r.rank <= 100
            else:
                rank[i, at] = r.rank_train
    # Samsung is always a member once the universe exists. Before that it would be alone and, with one weight per day,
    # those few days would outweigh all its later ones.
    rank[0] = np.where((np.arange(n) >= ds.inp.lookback - 1) & (years >= ranks["year"].min()), 0, np.inf)
    for h in ctx.horizons:  # the single-stock labels are the reference for Samsung
        y[h][0] = ctx.frame[f"y_h{h}"].to_numpy(float)
    names = [*z.columns, "own_missing5", *(f"{g}_missing5" for g in LINEAR_ROLES[1:]), "own_age", *(f"{g}_age" for g in LINEAR_ROLES[1:])]
    return Panel(symbols, np.stack(raw), np.stack(ret), y, rank, unseen, names, np.isin(symbols, funds))


class Work:
    """Standardized panel inputs per block, fitted on rows before the block."""

    def __init__(self, p: Panel, ds: Designs, size: int, cfg: dict):
        self.p, self.ds, self.size, self.cfg = p, ds, size, cfg
        self.member = p.rank <= size
        self.use = self.member | p.unseen
        self.e = np.where(np.isfinite(p.rank), 1 - 2 * np.minimum(p.rank, size) / size, 0.0)  # past-only liquidity, -1..1
        self._z: dict[int, np.ndarray] = {}

    def z(self, v: int) -> np.ndarray:
        if v not in self._z:
            p, A = self.p, len(self.p.symbols)
            sd = np.array([np.nanstd(r[:v]) if np.isfinite(r[:v]).sum() >= MIN_LABELS else np.nan for r in p.ret_sd_obs])
            mid = np.nanmedian(sd[self.use[:, :v].any(1)])  # stocks that enter the panel later do not count yet
            sd = np.maximum(np.where(np.isfinite(sd), sd, mid), self.cfg["panel"]["scale_floor"] * mid)
            x = p.raw.copy()
            x[:, :, :OWN_COLS] /= sd[:, None, None]
            train = self.member.copy()
            train[:, v:] = False
            flat = np.concatenate([x[train], x.reshape(-1, x.shape[2])])
            self._z = {v: standardize(flat, slice(0, int(train.sum())))[int(train.sum()):].reshape(A, -1, x.shape[2])}
        return self._z[v]

    def pairs(self, v: int, with_e: bool) -> tuple[np.ndarray, list[str]]:
        """Signed products with the stock's own 5-day return in the target role (common schema), [A, n, q]."""
        # REQ: HR-SPEC-§7.2 (own return and related firms mapped to common roles)
        z, u, ds = self.z(v), self.ds.stage(v)[1], self.ds
        own = z[:, :, self.p.names.index(f"ret_{self.cfg['representative_window']}d")]
        names, at = ds.inp.layout.names, ds.at["samsung"]
        col = lambda j: own if j == at else np.broadcast_to(u[:, j, ds.rep], own.shape)  # noqa: E731
        parts = [col(a) * col(b) for a, b in ds.pairs]
        labels = [f"{'own' if a == at else names[a]}*{names[b]}" for a, b in ds.pairs]
        if with_e:
            parts += [q * self.e for q, (a, _) in zip(list(parts), ds.pairs, strict=True) if a == at] + [own * self.e]
            labels += [f"e*{k}" for k, (a, _) in zip(list(labels), ds.pairs, strict=True) if a == at] + ["e*own"]
        used = sorted({j for q in ds.pairs for j in q})
        s = ds.status(v, used)
        parts += [np.broadcast_to(s[:, : len(used)].mean(1), own.shape), np.broadcast_to(s[:, len(used):].mean(1), own.shape)]
        return np.stack(parts, -1), [*labels, "missing", "age"]


    def spline_fit(self, v: int, width: int, rows: tuple[np.ndarray, np.ndarray]):
        """Function (assets, days) -> [rows, columns]: cubic splines of the mains and e_i x mains, knots from training rows."""
        # REQ: HR-SPEC-§7.1 (n(X, e_i) on the panel)
        z, u, ds = self.z(v), self.ds.stage(v)[1], self.ds
        keep = [i for i, c in enumerate(self.p.names) if not c.startswith("ret_lag") or c == "ret_lag0"]
        keep = [i for i in keep if not self.p.names[i].endswith(("_missing5", "_age"))]
        rest = [j for j in range(u.shape[1]) if j != ds.at["samsung"]]

        def mains(i, t):
            return np.column_stack([z[i, t][:, keep], u[t][:, rest, ds.rep]]).astype(np.float32)

        m = mains(*(r[:: max(1, len(rows[0]) // 50000)] for r in rows))
        fits = []
        for j in range(m.shape[1]):
            s = SplineTransformer(n_knots=width - 2, degree=3, knots="quantile", include_bias=False, extrapolation="constant")
            try:
                fits.append(s.fit(m[:, [j]]))
            except ValueError:  # an input that never varied yet
                fits.append(None)

        def apply(i, t):
            x = mains(i, t)
            parts = [np.zeros((len(x), width), np.float32) if s is None else s.transform(x[:, [j]]) for j, s in enumerate(fits)]
            return np.column_stack([*parts, x[:, : len(keep)] * self.e[i, t][:, None]]).astype(np.float32)

        return apply


def levels(y: np.ndarray, h: int, cfg: dict) -> np.ndarray:
    """Historical mean per stock and block; a stock with a short history gets the zero return."""
    # REQ: HR-SPEC-§3.1 (fixed fallback for new stocks)
    out = np.full_like(y, np.nan)
    for v in starts(cfg, y.shape[1]):
        past = y[:, : v - h]
        k = np.isfinite(past).sum(1)
        out[:, v:v + cfg["grid"]["step"]] = np.where(k >= MIN_LABELS, np.nansum(past, 1) / np.maximum(k, 1), 0.0)[:, None]
    return out


def scales(target: np.ndarray, ok: np.ndarray, v: int, h: int, floor: float) -> np.ndarray:
    # REQ: HR-SPEC-§7.1 (train-only robust scale with a floor)
    s = np.array([robust_scale(t[:v - h][o[:v - h]]) if o[:v - h].sum() >= 100 else np.nan for t, o in zip(target, ok, strict=True)])
    mid = np.nanmedian(s)
    return np.maximum(np.where(np.isfinite(s), s, mid), floor * mid)


def pooled(x: np.ndarray, r: np.ndarray, w: np.ndarray, alphas) -> np.ndarray:
    g, c = solvers.gram(x, r[:, None], w)
    return solvers.ridge(g, c, alphas)[:, :, 0]


def partial(x: np.ndarray, r: np.ndarray, w: np.ndarray, who: np.ndarray, n_assets: int, grid: list[tuple[float, float]]):
    """[(beta, b [A, d])]: min mean_w (r - x(beta + b_i))^2 + a |beta|^2 + rho sum |b_i|^2, solved exactly."""
    # REQ: HR-SPEC-§7.1 (partial pooling)
    d, W = x.shape[1], w.sum()
    G, C = np.zeros((n_assets, d, d)), np.zeros((n_assets, d))
    seen = np.unique(who)
    for i in seen:
        m = who == i
        xw = x[m] * w[m, None]
        G[i], C[i] = xw.T @ x[m] / W, xw.T @ r[m] / W
    share, out = np.mean([w[who == i].sum() / W for i in seen]), []
    for a, own in grid:
        S = np.linalg.inv(G + own * share * np.eye(d))
        GS = G @ S
        left = (G - GS @ G).sum(0) + a * np.eye(d)
        beta = np.linalg.solve(left, (C - np.einsum("ade,ae->ad", GS, C)).sum(0))
        b = np.einsum("ade,ae->ad", S, C - G @ beta)
        out.append((beta, b))
    return out


def trials(name: str, cfg: dict) -> tuple[list[Setting], int]:
    p, fixed = cfg["panel"], cfg["fixed"]["alpha"]
    if name == "P0-B":
        out = [Setting("z", "partial", a, own, (21 * 51, 1, 0, -own, -a)) for own in p["partial_own"] for a in p["partial_common"]]
    elif name == "P0-N":
        out = [Setting(f"spline:{k}", "ridge", a, size=(35 * k + 13, 1, 0, -a)) for k in cfg["spline_width"] for a in cfg["l2_grid"]]
    elif name.startswith("P1"):
        out = [Setting(k, "ridge", a, size=(q, 1, 20, -a)) for k, q in (("pair", 22), ("pair+e", 36)) for a in cfg["l2_grid"]]
    else:
        out = [Setting("z", "ridge", a, size=(21, 1, 0, -a)) for a in p["common_grid"]]
    return out, next(i for i, s in enumerate(out) if np.isclose(s.alpha, fixed))


def run_stage(name: str, wk: Work, y: np.ndarray, h: int, base: np.ndarray, level: np.ndarray, cfg: dict,
              decay: str = "uniform") -> dict:
    """Walk, selection and calibration on day-level panel losses. Returns served, d, lam, choice."""
    p, (A, n) = wk.p, y.shape
    vs, step = starts(cfg, n), cfg["grid"]["step"]
    back = cfg["selection"]["calibration_blocks"] * step
    ss, default = trials(name, cfg)
    first = name in ("P0-S", "P0-A", "P0-M", "P0-B")
    if first:
        target = np.stack([t - np.nan_to_num(anchor(t, h, MIN_LABELS)) for t in y])
    else:
        target = y - base
    ok = wk.member & np.isfinite(target)
    if name == "P0-S":
        ok[1:] = False
    if name == "P0-M":  # one stock a day: the number of rows of the single-stock fit
        # REQ: HR-SPEC-§7.2 (more stocks or more training rows?)
        draw = np.where(ok, np.random.default_rng(cfg["seed"]).random(ok.shape), -1.0)
        ok &= draw == draw.max(0)
    D = np.full((len(ss), A, n), np.nan, np.float32)
    sig = np.full((A, n), np.nan)
    seconds, rows_used = [], []
    for v in vs:
        t0, out = time.perf_counter(), slice(v, min(v + step, n))
        ref = wk.member & np.isfinite(target)
        s = scales(target, ref, v, h, cfg["panel"]["scale_floor"])
        sig[:, out] = s[:, None]
        tr = ok.copy()
        tr[:, v - h:] = False
        if decay.startswith("roll"):
            tr[:, : max(0, v - cfg["decay"][decay])] = False
        if tr.any(0).sum() < cfg["grid"]["min_rows"]:
            continue
        who, day = np.nonzero(tr)
        w = (1 / tr.sum(0).clip(1))[day]  # REQ: HR-SPEC-§7.1 (each day has weight one)
        if decay.startswith("half"):  # REQ: HR-SPEC-§8 (the same origins as the single-stock comparison)
            w = w * decay_weights(day, v, cfg["decay"][decay])
        r = target[who, day] / s[who]
        for key in dict.fromkeys(q.design for q in ss):
            at = [i for i, q in enumerate(ss) if q.design == key]
            if key.startswith("spline"):
                f_x = wk.spline_fit(v, int(key[7:]), (who, day))
                ii, tt = np.indices((A, out.stop - out.start))
                x, x_new = f_x(who, day), f_x(ii.ravel(), tt.ravel() + v)
                mean = np.average(x, axis=0, weights=w)
                sd = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
                sd = np.where(sd > 1e-6, sd, np.inf)
                x -= mean.astype(np.float32)
                x /= sd.astype(np.float32)
                b = pooled(x, r, w, [ss[i].alpha for i in at])
                f = (((x_new - mean) / sd) @ b.T).reshape(A, -1, len(at))
                for q, i in enumerate(at):
                    D[i, :, out] = f[:, :, q] * s[:, None]
                continue
            x_all = wk.z(v) if key == "z" else wk.pairs(v, key == "pair+e")[0]
            x = x_all[who, day]
            if not first:
                mean = np.average(x, axis=0, weights=w)
                sd = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
                sd = np.where(sd > 1e-8, sd, np.inf)
                x, x_out = (x - mean) / sd, (x_all[:, out] - mean) / sd
            else:
                x_out = x_all[:, out]
            if name == "P0-B":
                for i, (beta, b) in zip(at, partial(x, r, w, who, A, [(ss[i].alpha, ss[i].l1_ratio) for i in at]), strict=True):
                    D[i, :, out] = np.einsum("and,ad->an", x_out, beta + b) * s[:, None]
            else:
                f = x_out @ pooled(x, r, w, [ss[i].alpha for i in at]).T
                for q, i in enumerate(at):
                    D[i, :, out] = f[:, :, q] * s[:, None]
        seconds.append(time.perf_counter() - t0)
        rows_used.append(len(who))
    # day-level losses of the members (P0-S: Samsung only)
    see = wk.member & np.isfinite(y) & np.isfinite(base)
    if name == "P0-S":
        see[1:] = False
    cnt = see.sum(0)
    day_mean = lambda a: np.where(cnt > 0, np.where(see, a, 0).sum(0) / np.maximum(cnt, 1), np.nan)  # noqa: E731
    resid = (y - base) / sig
    e2 = np.stack([day_mean((resid - D[i] / sig) ** 2) for i in range(len(ss))])
    e2[:, ~np.isfinite(D[0, 0])] = np.nan
    b2 = day_mean(((y - level) / sig) ** 2)
    served, d, lam, choice = base.copy(), np.full((A, n), np.nan), np.zeros(len(vs)), np.full(len(vs), -1)
    for k, v in enumerate(vs):
        out = slice(v, min(v + step, n))
        if not np.isfinite(D[0, 0, out]).all():
            continue
        c = choice[k] = select(e2, b2, h, v - back, cfg, cfg["selection"]["primary"], default, [q.size for q in ss])
        d[:, out] = D[c][:, out]
        if v - back < vs[0] or not np.isfinite(D[c, 0, v - back]):
            continue
        cal = slice(v - back, v - h)
        z = D[c] / sig
        num, sq = day_mean(resid * z)[cal], day_mean(z ** 2)[cal]
        good = np.isfinite(num) & np.isfinite(sq)
        den = sq[good].sum() + eta_for(np.sqrt(sq[good]), h)
        lam[k] = np.clip(num[good].sum() / den, 0, 1) if den > 0 else 0.0
        if lam[k] > 0:
            served[:, out] = base[:, out] + lam[k] * D[c][:, out]
    return {"served": served, "base": base, "d": d, "lam": lam, "choice": choice, "scale": sig, "seconds": float(np.sum(seconds)),
            "rows": rows_used[-1], "settings": ss, "stocks": len(np.unique(np.nonzero(ok)[0]))}


def run(wk: Work, y: np.ndarray, h: int, cfg: dict, decays: bool = False, mains: bool = False, funds: bool = False) -> tuple[dict, np.ndarray]:
    level, out = levels(y, h, cfg), {}
    if decays:
        for d in cfg["decay"]:
            if d != "uniform":
                for k in ("P0-A", "P0-B"):
                    out[f"{k}|{d}"] = run_stage(k, wk, y, h, level, level, cfg, d)
        return out, level
    if mains:
        low = level
        for k in ("P0-B", "P0-N", "P1-H3"):
            out[k] = run_stage(k, wk, y, h, low, level, cfg)
            low = out[k]["served"]
        return out, level
    for k in ("P0-A", "P0-B", "P1") if funds else ("P0-S", "P0-A", "P0-M", "P0-B", "P1"):
        out[k] = run_stage(k, wk, y, h, out["P0-B"]["served"] if k == "P1" else level, level, cfg)
    return out, level


def date_losses(y, mu, level, scale, who) -> tuple[np.ndarray, np.ndarray]:
    """Day-level mean squared error of the forecast and of the mean over the stocks in ``who``."""
    see = who & np.isfinite(y) & np.isfinite(mu)
    k = see.sum(0)
    f = lambda a: np.where(see, ((y - a) / scale) ** 2, 0).sum(0)[k > 0] / k[k > 0]  # noqa: E731
    return f(mu), f(level)


def planted(wk: Work, cfg: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """signal -> (y, planted part) with a common shock in the noise (HR-SPEC §9.1)."""
    v0 = cfg["grid"]["first_test"]
    z, rng, rho = wk.z(v0), np.random.default_rng(cfg["seed"]), cfg["synthetic"]["gate_rho"]
    A, n = z.shape[:2]
    col = {c: z[:, :, i] for i, c in enumerate(wk.p.names)}
    fit = wk.member.copy()
    fit[:, v0:] = False
    unit = lambda a: (a - a[fit].mean()) / a[fit].std()  # noqa: E731
    fx = wk.ds.stage(v0)[1][:, wk.ds.at["usd_krw"], wk.ds.rep]
    common, pair = unit(col["ret_5d"]), unit(col["ret_5d"] * fx)
    own = unit(rng.standard_normal(A)[:, None] * col["market_5d"])
    noise = np.sqrt(0.3) * rng.standard_normal(n) + np.sqrt(0.7) * rng.standard_normal((A, n))
    live = wk.use & np.isfinite(wk.p.y[1])
    s = {"null": (0 * common, 0.0), "common": (common, rho), "common+own": (np.sqrt(0.7) * common + np.sqrt(0.3) * own, rho),
         "own_x_fx": (pair, rho)}
    return {k: (np.where(live, np.sqrt(r) * q + np.sqrt(1 - r) * noise, np.nan), np.sqrt(r) * q) for k, (q, r) in s.items()}


def write_scores(wk: Work, ctx, cfg: dict, test: np.ndarray) -> int:
    """Forecasts of all member days. The evaluation files hold only days whose label was observed later, and picking
    stocks from those would use the knowledge that a stock is still traded h days ahead."""
    # REQ: SPEC-§1.2-02
    out, i, t = [], *np.nonzero(wk.member & test)
    for h in ctx.horizons:
        res, level = run(wk, wk.p.y[h], h, cfg)
        for name in ("P0-S", "P0-A", "P0-B", "P1"):
            out.append(pd.DataFrame({"model": name, "h": h, "asset_id": np.array(wk.p.symbols)[i], "pos": t, "m": level[i, t],
                                     "mu": res[name]["served"][i, t]}).astype({"model": "category", "asset_id": "category"}))
        print("scores", h, flush=True)
    d = pd.concat([q.astype({"model": str, "asset_id": str}) for q in out], ignore_index=True)
    old = pd.read_parquet(OUT / "artifacts" / "predictions.parquet", columns=["size", "model", "h", "asset_id", "pos", "mu"])
    old = old[old["size"] == wk.size].astype({"model": str, "asset_id": str}).drop(columns="size")
    both = d.merge(old, on=["model", "h", "asset_id", "pos"], suffixes=("", "_saved"))
    print("rows", len(d), "also in the evaluation file", len(both), "largest difference", (both["mu"] - both["mu_saved"]).abs().max())
    d.to_parquet(OUT / "artifacts" / "scores.parquet", index=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--decay", action="store_true", help="W0 for the pooled ridges, primary size")
    ap.add_argument("--mains", action="store_true", help="pooled spline mains and the pairs on top of them, primary size")
    ap.add_argument("--etf", action="store_true", help="the pooled stages with Korean ETFs as further targets, primary size")
    ap.add_argument("--scores", action="store_true", help="forecasts of every member day, primary size, for src/tchin/hr/pick.py")
    a = ap.parse_args(argv)
    cfg = rr.load_config(CONFIG)
    rc = rr.load_config(Path(cfg["inputs"]))
    ctx = rr.context(rc)
    ds = Designs(rr.make_inputs(ctx, rc, "cpu"), cfg)
    assets = json.loads(Path("data/manifests/panel_v1_train.json").read_text(encoding="utf-8"))["assets"]
    pan = load(ctx, ds, cfg["panel"]["primary_size"] if a.etf else max(cfg["panel"]["sizes"]),
               gone=frozenset(s for s, m in assets.items() if m["status"] == "delisted"), etf=ETF if a.etf else None)
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
    first, n = cfg["grid"]["first_test"], len(ctx.dates)
    test = np.zeros(n, bool)
    test[first:] = True
    if a.scores:
        return write_scores(Work(pan, ds, cfg["panel"]["primary_size"], cfg), ctx, cfg, test)
    rows, log, saved = [], {}, []
    for size in [cfg["panel"]["primary_size"]] if a.synthetic or a.decay or a.mains or a.etf else cfg["panel"]["sizes"]:
        wk = Work(pan, ds, size, cfg)
        jobs = ([(k, 1, y, s) for k, (y, s) in planted(wk, cfg).items()] if a.synthetic
                else [(f"h{h}", h, pan.y[h], None) for h in ctx.horizons])
        for key, h, y, truth in jobs:
            res, level = run(wk, y, h, cfg, a.decay, a.mains, a.etf)
            unit = next(iter(res.values()))["scale"]  # losses of all models in one unit
            for name, r in res.items():
                groups = {"samsung": np.arange(len(y))[:, None] == 0, "members": wk.member & ~pan.etf[:, None], "unseen": pan.unseen}
                if a.etf:
                    groups["etf"] = wk.member & pan.etf[:, None]
                for g, who in groups.items():
                    who = np.broadcast_to(who, y.shape) & test
                    e, b = date_losses(y, r["served"], level, unit, who)
                    q, _ = date_losses(y, r["base"] + np.nan_to_num(r["d"]),
                                       level, unit, who)
                    row = {"size": size, "series": key, "h": h, "model": name, "group": g, "r2": 1 - e.sum() / b.sum(),
                           "r2_raw": 1 - q.sum() / b.sum(), "days": len(e), "lam": r["lam"][-17:].mean()}
                    if truth is not None:
                        o, _ = date_losses(y, truth, level, unit, who)
                        row["r2_oracle"] = 1 - o.sum() / b.sum()
                        row["recovery"] = row["r2"] / row["r2_oracle"] if row["r2_oracle"] >= cfg["synthetic"]["oracle_floor"] else np.nan
                    rows.append(row)
                log[f"{size}/{key}/{name}"] = {k: r[k] for k in ("seconds", "rows", "stocks")} | {
                    "lam": r["lam"].round(4).tolist(), "choice": r["choice"].tolist()}
                if not (a.synthetic or a.decay):
                    i, t = np.nonzero(wk.use & test & np.isfinite(y))
                    saved.append(pd.DataFrame({"size": size, "model": name, "h": h, "asset_id": np.array(pan.symbols)[i], "pos": t,
                                               "member": wk.member[i, t], "y": y[i, t], "m": level[i, t], "mu": r["served"][i, t],
                                               "scale": r["scale"][i, t]}).astype({"asset_id": "category", "model": "category"}))
            print(size, key, {k: round(r["seconds"], 1) for k, r in res.items()}, flush=True)
    t = pd.DataFrame(rows)
    more = "_mains" if a.mains else "_etf" if a.etf else ""
    tag = "synthetic" if a.synthetic else "decay" if a.decay else "real"
    tag += more
    if tag != "real":  # the real run is reported by panel_report
        t.to_csv(OUT / f"{tag}.csv", index=False)
    (OUT / f"{tag}_log.json").write_text(json.dumps(log), encoding="utf-8")
    if saved:
        pd.concat(saved, ignore_index=True).to_parquet(OUT / "artifacts" / f"predictions{more}.parquet", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 500)
    print(t.pivot_table(index=["size", "group", "model"], columns="series" if a.synthetic else "h",
                        values="recovery" if a.synthetic else "r2").round(4).to_string())
    if a.synthetic:
        print(t[t["series"] == "null"].pivot(index="model", columns="group", values="r2").round(5).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
