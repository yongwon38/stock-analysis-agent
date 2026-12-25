"""Picking stocks with the panel forecasts: simulated portfolios after cost (HR-SPEC §2 trading apart from the mean, §11).

    python -m src.tchin.hr.panel --scores      forecasts of every traded member day
    python -m src.tchin.hr.pick

Rules, costs and the judged portfolio are fixed in configs/hr_chin_select.yaml. Research evaluation, not an order path.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.evaluation import portfolio as pf
from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/hr_chin_select.yaml"), Path("experiments/hr_chin_pick")
SAMSUNG = "005930"


def top(score: np.ndarray, k: int) -> np.ndarray:
    """Equal weights on the k best scores of each day; a day without scores stays NaN (keep the position)."""
    out = np.full(score.shape, np.nan)
    for t, s in enumerate(score):
        at = np.flatnonzero(np.isfinite(s))
        if len(at):
            pick = at[np.argsort(-s[at], kind="mergesort")[:k]]
            out[t] = 0.0
            out[t, pick] = 1.0 / len(pick)
    return out


def buffered(score: np.ndarray, member: np.ndarray, k: int, width: int) -> np.ndarray:
    """k equal weights; a stock stays while it is among the best ``width * k``. Unchanged days are NaN: nothing is traded.

    A member that did not trade today has no score and stays; a stock that left the universe goes.
    """
    out, held = np.full(score.shape, np.nan), []
    for t, s in enumerate(score):
        at = np.flatnonzero(np.isfinite(s))
        if not len(at):
            continue
        order = list(at[np.argsort(-s[at], kind="mergesort")])
        good = set(order[: width * k])
        new = [j for j in held if j in good or (member[t, j] and not np.isfinite(s[j]))]
        new += [j for j in order if j not in new][: k - len(new)]
        if set(new) != set(held):
            out[t] = 0.0
            out[t, new] = 1.0 / len(new)
            held = new
    return out


def yearly(live: np.ndarray, year: np.ndarray) -> np.ndarray:
    """Equal weight on every member, renewed on the first day of each year that has prices."""
    out, done = np.full(live.shape, np.nan), None
    for t, y in enumerate(year):
        if y != done and live[t].any():
            out[t] = live[t] / live[t].sum()
            done = y
    return out


def lose_at_delisting(m: pf.Market, gone: list[str]) -> pf.Market:
    """The market in which a delisted stock is worth nothing after its last trading day."""
    day = m.day.copy()
    for j, s in enumerate(m.symbols):
        if s in gone and 0 <= m.last[j] < len(m.dates) - 1:
            day[m.last[j], j] = -1.0
    return dataclasses.replace(m, day=day)


def main() -> int:
    cfg = rr.load_config(CONFIG)
    pc = rr.load_config(Path(cfg["panel_config"]))
    ctx = rr.context(rr.load_config(Path(pc["inputs"])))
    first, n = pc["grid"]["first_test"], len(ctx.dates)
    raw = pd.read_parquet(cfg["scores"])
    symbols = sorted(raw["asset_id"].astype(str).unique())
    m = pf.load_panel_market(Path("data/raw/panel_v1"), Path("data/clean/panel_v1/moves.parquet"), symbols, ctx.dates)
    past5 = pd.DataFrame(m.close).pct_change(5, fill_method=None).to_numpy()  # before the window is cut: uses days <= t only
    mom = pf.momentum(m).to_numpy()
    raw["j"] = pd.Index(symbols).get_indexer(raw["asset_id"].astype(str))

    def grid(q: pd.DataFrame, col: str) -> np.ndarray:
        a = np.full((n, len(symbols)), np.nan)
        a[q["pos"], q["j"]] = q[col]
        return a[first:]

    member = np.zeros((n, len(symbols)), bool)
    one = raw[(raw["model"] == "P0-B") & (raw["h"] == 1)]
    member[one["pos"], one["j"]] = True  # members, traded or not
    w = m.window(first, n)
    member = member[first:]
    live = member & w.ok
    hole = live.sum(1) < cfg["min_priced_share"] * member.sum(1)  # the source lacks most prices of these days
    live[hole] = False
    clean = lambda a: np.where(live, a, np.nan)  # noqa: E731
    scores = {(k, h): clean(grid(raw[(raw["model"] == k) & (raw["h"] == h)], "mu"))
              for k in [*cfg["grid"]["models"], "P0-S"] for h in cfg["grid"]["horizons"]}
    c = cfg["control_horizon"]
    scores |= {("mean", c): clean(grid(raw[(raw["model"] == "P0-B") & (raw["h"] == c)], "m")),
               ("reversal", c): clean(-past5[first:]), ("momentum", c): clean(mom[first:])}
    # equal weight on all members, renewed once a year when the universe changes, so its cost is small
    year = w.dates.year.to_numpy()
    ew = yearly(live, year)
    only = np.full(live.shape, np.nan)
    only[0] = np.arange(len(symbols)) == symbols.index(SAMSUNG)
    kospi = ctx.frame["index_kospi_close__ret"].fillna(0).to_numpy()[first:]

    plans = {("equal weight", 1, len(symbols), "yearly"): (ew, 1), ("Samsung", 1, 1, "hold"): (only, 1)}
    for (k, h), s in scores.items():
        for q in cfg["grid"]["picks"]:
            plans[k, h, q, "tranche"] = (top(s, q), h)
            plans[k, h, q, "buffer"] = (buffered(s, member, q, cfg["buffer"]), 1)

    rows, curves, split = [], {}, []
    gone = [s for s, a in json.loads(Path("data/manifests/panel_v1_train.json").read_text(encoding="utf-8"))["assets"].items()
            if a["status"] == "delisted"]
    worst = lose_at_delisting(w, gone)
    p = cfg["primary"]
    key = (p["model"], p["horizon"], p["picks"], p["rule"])
    for cost in cfg["costs_per_side"]:
        bench = pf.simulate(w, ew, 1, cost)["equity"]
        part = []
        for name, (target, h) in plans.items():
            sim = pf.simulate(w, target, h, cost)
            eq = sim["equity"]
            ex = np.diff(np.log(eq)) - np.diff(np.log(bench))
            row = dict(zip(("model", "h", "picks", "rule"), name, strict=True)) | {"cost": cost, **pf.summarize(sim, bench, h)}
            if name[0] != "equal weight":
                lo, hi = block_bootstrap_ci(ex, 20)
                row |= {"excess": ex.mean() * 252, "excess_lo": lo * 252, "excess_hi": hi * 252}
                half = 8 * pc["grid"]["step"]
                row |= {"excess_first8": ex[:half].mean() * 252, "excess_last9": ex[half:].mean() * 252,
                        "years_ahead": int((pd.Series(ex, index=year[1:]).groupby(level=0).sum() > 0).sum()), "years": len(set(year[1:]))}
            row["final_delisting_zero"] = pf.START_CAPITAL * pf.simulate(worst, target, h, cost)["equity"][-1]
            part.append(row)
            curves["|".join(map(str, (*name, cost)))] = pf.START_CAPITAL * eq
            if name == key and cost == p["cost"]:
                blocks = {b: [x * 252 for x in block_bootstrap_ci(ex, b)] for b in cfg["sensitivity"]["blocks"]}
                split = pd.Series(ex, index=year[1:]).groupby(level=0).sum()
        pf.add_luck_and_verdict(part)
        rows += part
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "artifacts").mkdir(exist_ok=True)
    t.to_csv(OUT / "portfolios.csv", index=False)
    pd.DataFrame(curves, index=w.dates).to_parquet(OUT / "artifacts" / "equity.parquet")
    split.rename("excess_log_return").to_csv(OUT / "primary_by_year.csv", index_label="year")

    # how large the orders are against the trading of the day before
    value = {}
    for s in symbols:
        f = pd.read_parquet(Path("data/raw/panel_v1/prices") / f"{s}.parquet").set_index("trade_date")
        value[s] = (f["close"] * f["volume"]).reindex(ctx.dates)
    value = pd.DataFrame(value)[symbols].to_numpy()[first:]
    picked = value[np.nan_to_num(plans[key][0]) > 0]
    main_row = t[(t["model"] == key[0]) & (t["h"] == key[1]) & (t["picks"] == key[2]) & (t["rule"] == key[3]) & (t["cost"] == p["cost"])].iloc[0]
    verdict = {"primary": p, "passes": bool(main_row["excess_lo"] > 0), "excess_per_year": main_row["excess"],
               "interval": [main_row["excess_lo"], main_row["excess_hi"]], "blocks": blocks, "luck_adjusted": main_row["luck_adjusted"],
               "smallest_daily_value_krw_of_a_pick": float(np.nanmin(picked)), "largest_order_krw": float(
                   curves["|".join(map(str, (*key, p["cost"])))].max() / key[1] / key[2])}
    k = np.exp(np.cumsum(kospi[1:]))
    mf.write_json(OUT / "manifest.json", {
        "written_at": mf.utc_now(), "config": cfg, "config_sha256": mf.sha256_lf(CONFIG), "verdict": verdict,
        "scores_sha256": hashlib.sha256(Path(cfg["scores"]).read_bytes()).hexdigest(), "first": str(w.dates[0].date()),
        "last": str(w.dates[-1].date()), "p_start": str(ctx.cfg.p_start), "stocks": len(symbols), "kospi_final_krw": float(1e7 * k[-1]),
        "code_sha256": {q: mf.sha256_lf(Path(q)) for q in ("src/tchin/hr/pick.py", "src/tchin/hr/panel.py", "src/tchin/evaluation/portfolio.py")},
        "seed": pc["seed"], "days_without_prices": [str(x.date()) for x in w.dates[hole]], "scope": "development windows only; the locked period P is not used", "environment": mf.environment(), **mf.git_info()})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500)
    see = ["model", "h", "picks", "rule", "final_krw", "cagr", "sharpe", "max_drawdown", "alpha_t", "exposure", "turnover_per_year", "excess", "excess_lo",
           "excess_hi", "excess_first8", "excess_last9", "years_ahead", "years", "luck_adjusted", "verdict", "final_delisting_zero"]
    for cost, q in t.groupby("cost"):
        print("\ncost per side", cost)
        print(q[see].round({c: 3 for c in see}).to_string(index=False))
    print(json.dumps(verdict, indent=1, default=float), "KOSPI", 1e7 * k[-1], w.dates[0], w.dates[-1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
