"""Relative 20-day returns of 50 stocks: the HR-CHIN panel structure on a cross-sectional target.

    python -m src.tchin.hr.relative [--time]

Target, inputs, comparators, portfolio and the four conditions are fixed in configs/relative_return.yaml. ``--time`` fits the
models on noise and prints seconds only. Research evaluation, not an order path.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.tchin.evaluation import portfolio as pf
from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.hr import pick
from src.tchin.hr.core import eta_for, select, starts
from src.tchin.hr.panel import partial, pooled
from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/relative_return.yaml"), Path("experiments/relative_return")
COMPARATORS = ("momentum", "linear", "lgbm")


# ------------------------------------------------------------------ target and inputs


def forward_return(m: pf.Market, hold: int) -> np.ndarray:
    """Open of t+1 to open of t+1+hold, [n, S]. After its last trade a stock keeps its last price."""
    # REQ: SPEC-§1.2-07 (delisted names stay), SPEC-§1.2-08
    close = np.cumprod((1 + m.gap) * (1 + m.day), axis=0)
    open_ = np.vstack([np.ones((1, close.shape[1])), close[:-1]]) * (1 + m.gap)
    out = np.full(open_.shape, np.nan)
    out[: -(hold + 1)] = open_[hold + 1:] / open_[1:-hold] - 1
    return out


def relative(ret: np.ndarray, live: np.ndarray, clip: float) -> np.ndarray:
    """Minus the mean of the members of the day, over their standard deviation."""
    x = np.where(live & np.isfinite(ret), ret, np.nan)
    k = np.isfinite(x).sum(1, keepdims=True)
    c = np.where(k > 0, np.nansum(x, 1, keepdims=True) / np.maximum(k, 1), np.nan)
    sd = np.sqrt(np.nansum((x - c) ** 2, 1, keepdims=True) / np.maximum(k, 1))
    return np.clip((x - c) / np.where((k >= 5) & (sd > 0), sd, np.nan), -clip, clip)


def stock_inputs(m: pf.Market, value: np.ndarray) -> dict[str, np.ndarray]:
    """Raw inputs from closes and traded values up to day t."""
    # REQ: SPEC-§1.2-02
    w = pd.DataFrame(np.cumprod((1 + m.gap) * (1 + m.day), axis=0))
    seen = pd.DataFrame(np.isfinite(m.close))
    w = w.where(seen)
    r, v = w.pct_change(fill_method=None), pd.DataFrame(value)
    lo, hi = w.rolling(20).min(), w.rolling(20).max()
    mean = lambda k: np.log(v.rolling(k, min_periods=k // 2).mean().where(lambda a: a > 0))  # noqa: E731
    out = {"ret_5": w / w.shift(5) - 1, "ret_20": w / w.shift(20) - 1, "mom_6": w.shift(21) / w.shift(126) - 1,
           "mom_12": w.shift(21) / w.shift(252) - 1, "vol_60": r.rolling(60).std(), "value_change": mean(20) - mean(120),
           "high_250": w / w.rolling(250).max(), "range_20": (w - lo) / (hi - lo).where(hi > lo), "liquidity": mean(60)}
    return {k: a.to_numpy(float) for k, a in out.items()}


def ranks(x: np.ndarray, live: np.ndarray) -> np.ndarray:
    """Rank among the members of the day from -1 to 1, centred; missing and outsiders are 0."""
    out = np.zeros(x.shape)
    for t in range(len(x)):
        at = np.flatnonzero(live[t] & np.isfinite(x[t]))
        if len(at) > 1:
            out[t, at] = 2 * (stats.rankdata(x[t, at]) - 1) / (len(at) - 1) - 1
    return out


# ------------------------------------------------------------------ models


class Fit:
    """Walk-forward stages on [n, S] arrays; every block sees only labels that ended before it."""

    def __init__(self, X: np.ndarray, market, y: np.ndarray, live: np.ndarray, h: int, cfg: dict):
        self.X, self.market, self.y, self.live, self.h, self.cfg = X, market, y, live, h, cfg
        self.vs = starts(cfg, len(y))
        self.ok = live & np.isfinite(y)

    def train(self, v: int):
        ok = self.ok.copy()
        ok[max(0, v - self.h):] = False  # REQ: SPEC-§8.1-02 (label_end before the block)
        day, who = np.nonzero(ok)
        return day, who, (1 / ok.sum(1).clip(1))[day]

    def block(self, v: int) -> slice:
        return slice(v, min(v + self.cfg["grid"]["step"], len(self.y)))

    def pairs(self, v: int) -> np.ndarray:
        """[n, S, 54] stock rank x market state."""
        u = self.market(v)
        return np.einsum("tsk,tj->tskj", self.X, u).reshape(*self.y.shape, -1)

    def stage(self, kind: str, base: np.ndarray) -> dict:
        """Corrections of every setting on what ``base`` leaves, then selection and shrinkage as in HR-CHIN."""
        p, (n, S) = self.cfg["panel"], self.y.shape
        grid = ([(a, o) for o in p["partial_own"] for a in p["partial_common"]] if kind == "main"
                else [(a, None) for a in (p["common_grid"] if kind == "linear" else self.cfg["l2_grid"])])
        default = next(i for i, (a, _) in enumerate(grid) if np.isclose(a, self.cfg["fixed"]["alpha"]))
        D, coef = np.full((len(grid), n, S), np.nan), {}
        for v in self.vs:
            day, who, w = self.train(v)
            if len(np.unique(day)) < self.cfg["grid"]["min_rows"]:
                continue
            out, r = self.block(v), (self.y - base)[day, who]
            if not np.isfinite(r).all():  # the lower stage did not exist yet for these rows
                keep = np.isfinite(r)
                day, who, w, r = day[keep], who[keep], w[keep], r[keep]
                if len(np.unique(day)) < self.cfg["grid"]["min_rows"]:
                    continue
            x = self.pairs(v) if kind == "pairs" else self.X
            sd = np.sqrt(np.average(x[day, who] ** 2, axis=0, weights=w))  # no centring: a mean would only move whole days
            sd = np.where(sd > 1e-8, sd, np.inf)
            xs, new = x[day, who] / sd, x[out] / sd
            if kind == "main":
                for i, (b, own) in enumerate(partial(xs, r, w, who, S, grid)):
                    D[i, out] = np.einsum("tsd,sd->ts", new, b + own)
                    coef[v, i] = b
            else:
                for i, b in enumerate(pooled(xs, r, w, [a for a, _ in grid])):
                    D[i, out] = new @ b
                    coef[v, i] = b
        return self.serve(D, base, default, coef, grid)

    def serve(self, D, base, default, coef, grid) -> dict:
        cfg, back = self.cfg, self.cfg["selection"]["calibration_blocks"] * self.cfg["grid"]["step"]
        cnt = self.ok.sum(1)
        mean = lambda a: np.where(cnt > 0, np.where(self.ok, a, 0).sum(1) / np.maximum(cnt, 1), np.nan)  # noqa: E731
        resid = self.y - base
        e2 = np.stack([mean((resid - d) ** 2) for d in D])
        b2, served = mean(self.y ** 2), base.copy()
        lam, choice, used = np.zeros(len(self.vs)), np.full(len(self.vs), -1), {}
        for k, v in enumerate(self.vs):
            out = self.block(v)
            if not np.isfinite(D[:, out]).all():
                continue
            c = choice[k] = select(e2, b2, self.h, v - back, cfg, cfg["selection"]["primary"], default, [(i,) for i in range(len(grid))])
            if v - back < self.vs[0] or not np.isfinite(D[c, v - back]).all():
                continue
            cal = slice(v - back, v - self.h)
            num, sq = mean(resid * D[c])[cal], mean(D[c] ** 2)[cal]
            good = np.isfinite(num) & np.isfinite(sq)
            den = sq[good].sum() + eta_for(np.sqrt(sq[good]), self.h)
            lam[k] = np.clip(num[good].sum() / den, 0, 1) if den > 0 else 0.0
            served[out] = base[out] + lam[k] * D[c, out]
            used[v] = coef[v, c]
        return {"served": served, "lam": lam, "choice": choice, "coef": used}

    def boosted(self, params: dict, seed: int, first: int) -> np.ndarray:
        import lightgbm as lgb

        n, S = self.y.shape
        f = np.full((n, S), np.nan)
        for v in (q for q in self.vs if q >= first):
            u = self.market(v)
            both = lambda day, who: np.column_stack([self.X[day, who], u[day]])  # noqa: E731
            day, who, w = self.train(v)
            out = self.block(v)
            t, s = np.nonzero(np.ones((out.stop - out.start, S), bool))
            g = lgb.LGBMRegressor(**params, random_state=seed, n_jobs=8, deterministic=True, force_row_wise=True, verbosity=-1)
            f[out] = g.fit(both(day, who), self.y[day, who], sample_weight=w / w.mean()).predict(both(t + v, s)).reshape(-1, S)
        return f


def fit_all(f: Fit, cfg: dict, seed: int, first: int) -> dict:
    zero, sec, clock = np.zeros(f.y.shape), {}, time.perf_counter()

    def timed(name, value):
        nonlocal clock
        sec[name], clock = time.perf_counter() - clock, time.perf_counter()
        return value

    linear = timed("linear", f.stage("linear", zero))
    main = timed("main", f.stage("main", zero))
    pair = timed("pairs", f.stage("pairs", main["served"]))
    boost = timed("lgbm", f.boosted(cfg["lgbm"], seed, first))
    mom = cfg["inputs"]["stock"].index("mom_12")
    return {"scores": {"CHIN": pair["served"], "main": main["served"], "linear": linear["served"], "lgbm": boost, "momentum": f.X[:, :, mom]},
            "stages": {"linear": linear, "main": main, "pairs": pair}, "seconds": sec}


# ------------------------------------------------------------------ portfolios


def weights(score: np.ndarray, live: np.ndarray, member: np.ndarray, k: int, rule: str, width: int) -> np.ndarray:
    """Targets per day; a day whose scores are all equal carries no signal and holds every member equally."""
    s = np.where(live, score, np.nan)
    flat = np.array([bool(q.any()) and np.ptp(a[q]) < 1e-12 for a, q in zip(s, live, strict=True)])
    if rule == "tranche":
        out = pick.top(s, k)
        out[flat] = live[flat] / live[flat].sum(1, keepdims=True)
        return out
    return pick.buffered(np.where(flat[:, None], np.nan, s), member, k, width)


def judge(t: pd.DataFrame, cfg: dict) -> dict:
    p = cfg["portfolio"]
    q = t[(t["rule"] == p["rule"]) & (t["cost"] == p["judged_cost"])].set_index("model")
    c = q.loc["CHIN"]
    gates = {"beats_equal_weight": bool(c["excess_lo"] > 0), "beats_comparators": bool(all(c["excess"] > q.loc[k, "excess"] for k in COMPARATORS)),
             "recent_half": bool(c["excess_last9"] > 0), "real_profit": bool(c["final_krw"] > pf.START_CAPITAL)}
    return gates | {"passes": all(gates.values())}


# ------------------------------------------------------------------ run


def prepare(cfg: dict):
    from src.tchin.hr.features import Designs

    hc = rr.load_config(Path(cfg["panel_config"]))
    rc = rr.load_config(Path(cfg.get("series_config", hc["inputs"])))
    ctx = rr.context(rc)
    assert pd.DatetimeIndex(ctx.dates)[-1] < pd.Timestamp(ctx.cfg.p_start)  # REQ: SPEC-§8.1-04
    ds = Designs(rr.make_inputs(ctx, rc, "cpu"), hc)
    rk = pd.read_parquet(Path(cfg["clean"]) / "ranks.parquet")
    rk = rk[rk["rank_train"] <= cfg["universe"]["size"]]  # 50 a year, Samsung (0) among them
    symbols, dates = sorted(set(rk["symbol"])), pd.DatetimeIndex(ctx.dates)
    m = pf.load_panel_market(Path(cfg["raw"]), Path(cfg["clean"]) / "moves.parquet", symbols, dates)
    value = {}
    for s in symbols:
        f = pd.read_parquet(Path(cfg["raw"]) / "prices" / f"{s}.parquet").set_index("trade_date")
        value[s] = (f["close"] * f["volume"]).reindex(dates)
    value = np.where(m.ok, pd.DataFrame(value)[symbols].to_numpy(float), np.nan)
    member = np.zeros(m.ok.shape, bool)
    for r in rk.itertuples():
        member[dates.year == r.year, symbols.index(r.symbol)] = True
    member &= np.cumsum(m.ok, 0) >= cfg["universe"]["min_history"]
    member &= np.arange(len(dates))[:, None] <= m.last
    live = member & m.ok
    hole = live.sum(1) < cfg["portfolio"]["min_priced_share"] * member.sum(1)
    live[hole] = False
    return hc, ctx, ds, m, value, member, live


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--time", action="store_true")
    a = ap.parse_args(argv)
    cfg = rr.load_config(CONFIG)
    hc, ctx, ds, m, value, member, live = prepare(cfg)
    h = cfg["target"]["purge"]
    hc["selection"]["block_days"][h] = hc["selection"]["block_days"][20]
    first, n, S = hc["grid"]["first_test"], *live.shape
    ret = forward_return(m, cfg["target"]["hold"])
    y = relative(ret, live, cfg["target"]["clip"])
    raw = stock_inputs(m, value)
    X = np.stack([ranks(raw[k], live) for k in cfg["inputs"]["stock"]], -1)
    cols, c = [ds.at[g] for g in cfg["inputs"]["market"]], cfg["inputs"]["market_clip"]
    cache: dict = {}

    def market(v):
        if v not in cache:
            cache.clear()
            cache[v] = np.clip(np.nan_to_num(np.asarray(ds.stage(v)[1][:, cols, ds.rep], float)), -c, c)
        return cache[v]

    if a.time:
        y = np.where(np.isfinite(y), np.random.default_rng(99).standard_normal(y.shape), np.nan)
    print("days", n, "stocks", S, "members a day", int(np.median(member[first:].sum(1))), "labels", int(np.isfinite(y).sum()),
          "days without a signal", int((member.any(1) & ~live.any(1))[first:].sum()), flush=True)
    res = fit_all(Fit(X, market, y, live, h, hc), cfg, hc["seed"], first)
    print({k: round(s, 1) for k, s in res["seconds"].items()}, flush=True)
    if a.time:
        return 0

    w, lv, mb, p = m.window(first, n), live[first:], member[first:], cfg["portfolio"]
    year, dates = w.dates.year.to_numpy(), w.dates
    ew = pick.yearly(lv, year)
    sam = np.full(lv.shape, np.nan)
    sam[0] = np.arange(S) == m.symbols.index(pick.SAMSUNG)
    plans = {("equal weight", "yearly"): (ew, 1), ("Samsung", "hold"): (sam, 1)}
    for k, s in res["scores"].items():
        for rule in (p["rule"], p["other_rule"]):
            plans[k, rule] = (weights(s[first:], lv, mb, p["picks"], rule, p["buffer"]), cfg["target"]["hold"] if rule == "tranche" else 1)
    rows, curves, daily, half = [], {}, {}, 8 * hc["grid"]["step"]
    for cost in p["costs_per_side"]:
        bench, part = pf.simulate(w, ew, 1, cost)["equity"], []
        for (k, rule), (target, hold) in plans.items():
            sim = pf.simulate(w, target, hold, cost)
            ex = np.diff(np.log(sim["equity"])) - np.diff(np.log(bench))
            row = {"model": k, "rule": rule, "cost": cost, **pf.summarize(sim, bench, hold)}
            for b in (20, 60, 250) if k != "equal weight" else ():
                lo, hi = block_bootstrap_ci(ex, b)
                row |= {f"excess_lo{'' if b == 20 else b}": lo * 252, f"excess_hi{'' if b == 20 else b}": hi * 252}
            row |= {"excess": ex.mean() * 252, "excess_first8": ex[:half].mean() * 252, "excess_last9": ex[half:].mean() * 252}
            part.append(row)
            curves[f"{k}|{rule}|{cost}"] = pf.START_CAPITAL * sim["equity"]
            daily[k, rule, cost] = ex
        pf.add_luck_and_verdict(part)
        rows += part
    t = pd.DataFrame(rows)
    frame = lambda q: pd.DataFrame(np.where(lv, q[first:], np.nan))  # noqa: E731
    ic = []
    for k, s in res["scores"].items():
        for name, at in {"all": slice(None), "first8": slice(0, half), "last9": slice(half, None)}.items():
            ic.append({"model": k, "part": name, **pf.rank_ic(frame(s)[at], frame(ret)[at], h)})
    ic = pd.DataFrame(ic)
    against = {}
    for k in ("main", *COMPARATORS):
        d = daily["CHIN", p["rule"], p["judged_cost"]] - daily[k, p["rule"], p["judged_cost"]]
        lo, hi = block_bootstrap_ci(d, 20)
        against[k] = {"per_year": d.mean() * 252, "interval": [lo * 252, hi * 252]}
    split = pd.DataFrame({k: pd.Series(daily[k, p["rule"], p["judged_cost"]], index=year[1:]).groupby(level=0).sum() for k in res["scores"]})
    names = cfg["inputs"]["stock"]
    label = {"linear": names, "main": names, "pairs": [f"{q}*{g}" for q in names for g in cfg["inputs"]["market"]]}
    coef = pd.concat([pd.DataFrame({"stage": k, "block": str(ctx.dates[v].date()), "input": label[k], "coef": b, "lam": q["lam"][starts(hc, n).index(v)]})
                      for k, q in res["stages"].items() for v, b in q["coef"].items() if v >= first])
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "portfolios.csv", index=False)
    ic.to_csv(OUT / "rank_ic.csv", index=False)
    split.to_csv(OUT / "excess_by_year.csv", index_label="year")
    coef.to_csv(OUT / "coefficients.csv", index=False)
    pd.DataFrame(curves, index=dates).to_parquet(OUT / "artifacts" / "equity.parquet")
    np.savez_compressed(OUT / "artifacts" / "scores.npz", live=lv, ret=ret[first:], **{k: s[first:] for k, s in res["scores"].items()})
    verdict = judge(t, cfg)
    mf.write_json(OUT / "manifest.json", {
        "written_at": mf.utc_now(), "config": cfg, "config_sha256": mf.sha256_lf(CONFIG), "verdict": verdict, "against": against,
        "lam": {k: q["lam"].round(4).tolist() for k, q in res["stages"].items()}, "choice": {k: q["choice"].tolist() for k, q in res["stages"].items()},
        "seconds": res["seconds"], "first": str(dates[0].date()), "last": str(dates[-1].date()), "p_start": str(ctx.cfg.p_start), "stocks": S,
        "ranks_sha256": mf.sha256_lf(Path(cfg["clean"]) / "ranks.parquet"), "seed": hc["seed"],
        "code_sha256": {q: mf.sha256_lf(Path(q)) for q in ("src/tchin/hr/relative.py", "src/tchin/hr/pick.py", "src/tchin/hr/panel.py", "src/tchin/hr/core.py",
                                                           "src/tchin/evaluation/portfolio.py")},
        "scope": "development windows only; the locked period P is not used", "environment": mf.environment(), **mf.git_info()})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500)
    see = ["model", "rule", "cost", "final_krw", "cagr", "max_drawdown", "turnover_per_year", "excess", "excess_lo", "excess_hi", "excess_first8", "excess_last9",
           "luck_adjusted"]
    print(t[see].round(4).to_string(index=False), "\n", ic.round(4).to_string(index=False), "\n", split.round(3).to_string())
    print("lam", {k: q["lam"][-17:].round(2).tolist() for k, q in res["stages"].items()})
    print(json.dumps({"against": against, "verdict": verdict}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
