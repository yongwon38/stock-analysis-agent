"""The R0 cost-band rule filled at the day's close instead of the next open (HR-SPEC §2 trading apart from the mean, §11).

    python -m src.tchin.hr.after_hours

Rule and judged case are fixed in configs/r0_after_hours.yaml. Research evaluation, not an order path.
"""
from __future__ import annotations

import hashlib
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.evaluation import portfolio as pf
from src.tchin.evaluation.backtest import load_prices
from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.hr import band
from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/r0_after_hours.yaml"), Path("experiments/r0_after_hours")


def close_market(px: pd.DataFrame) -> pf.Market:
    """Row t+1 trades at the close of t, then earns close t -> close t+1. One extra row sells at the last close.

    ``pf.simulate`` trades the signal of row t at the start of row t+1, so the signal may use the close of t only.
    """
    # REQ: SPEC-§1.2-02, SPEC-§8.1-11
    c = px["close"].where(px["open"].notna()).to_numpy(float)
    filled = pd.Series(c).ffill().to_numpy()
    n = len(c)
    day, ok = np.zeros(n + 1), np.zeros(n + 1, bool)
    day[1:n] = np.nan_to_num(filled[1:] / filled[:-1] - 1)
    ok[1:] = np.isfinite(c)
    dates = pd.DatetimeIndex(px.index).append(pd.DatetimeIndex([px.index[-1] + pd.Timedelta(days=1)]))
    return pf.Market(dates, ["005930"], np.zeros((n + 1, 1)), day[:, None], ok[:, None], np.array([n]),
                     np.append(filled, filled[-1])[:, None])


def account(px: pd.DataFrame, pos: np.ndarray, cost: float, fill: str) -> dict:
    """``pos`` = 0/1 decided after each close. Equity has one value per day, plus the sale at the last close for ``close``."""
    if fill == "open":
        return band.run(band.market(px), pos, cost)
    a = band.run(close_market(px), np.append(pos, pos[-1]), cost)
    if fill == "close":
        return a
    b = band.run(band.market(px), pos, cost)
    ea, eb = a["equity"], np.append(b["equity"], b["equity"][-1])  # already sold at the last open
    xb = np.append(b["exposure"], b["exposure"][-1])
    eq = (ea + eb) / 2
    return {"equity": eq, "exposure": (ea * a["exposure"] + eb * xb) / (2 * eq), "turnover": (a["turnover"] + b["turnover"]) / 2}


def main() -> int:
    cfg = rr.load_config(CONFIG)
    base = rr.load_config(Path(cfg["base_config"]))
    pc = rr.load_config(Path(base["panel_config"]))
    ctx = rr.context(rr.load_config(Path(pc["inputs"])))
    first, dates = pc["grid"]["first_test"], pd.DatetimeIndex(ctx.dates)
    px = load_prices(Path("data/clean/s0_v4"), str(ctx.cfg.p_start)).reindex(dates)
    nv = pd.read_parquet(base["sensitivity"]["prices"]).set_index("trade_date")
    nv = nv[nv["volume"] > 0].reindex(dates)
    naver = px.assign(open=nv["open"].fillna(px["open"]), close=nv["close"].fillna(px["close"]))
    prices = {"s0_v4": px.iloc[first:], "naver": naver.iloc[first:]}
    p = pd.read_parquet(base["predictions"])
    p = p[p["model"] == "R0"]
    day = dates[first:]
    late = np.asarray(day >= pd.Timestamp(cfg["split"]))[1:]

    def forecast(h: int) -> np.ndarray:
        g, a = p[p["h"] == h], np.full(len(dates), np.nan)
        a[g["pos"]] = g["mu"]
        return a[first:]

    prim, blocks = cfg["primary"], base["sensitivity"]["blocks"]
    rows, curves, verdict = [], {}, {}
    for (name, q), cost, fill in itertools.product(prices.items(), cfg["grid"]["costs_per_side"], cfg["fills"]):
        bench = account(q, np.ones(len(day)), cost, fill)
        part = [{"model": "hold", "h": 0, "multiple": 0.0, "trades": 0, **pf.summarize(bench, bench["equity"], 1)}]
        for h, k in itertools.product(cfg["grid"]["horizons"], cfg["grid"]["multiples"]):
            pos = pf.positions(forecast(h), k * base["round_trip"])
            sim = account(q, pos, cost, fill)
            ex = np.diff(np.log(sim["equity"])) - np.diff(np.log(bench["equity"]))
            ci = {b: [x * 252 for x in block_bootstrap_ci(ex, b)] for b in blocks}
            n = len(late)
            part.append({"model": "R0", "h": h, "multiple": k, "trades": int(np.abs(np.diff(pos, prepend=0.0)).sum()),
                         "excess": ex.mean() * 252, "excess_lo": ci[20][0], "excess_hi": ci[20][1],
                         "excess_before_split": ex[:n][~late].mean() * 252, "excess_after_split": ex[:n][late].mean() * 252,
                         **pf.summarize(sim, bench["equity"], 1)})
            if (h, k, cost) == (prim["horizon"], prim["multiple"], prim["cost"]):
                curves |= {f"{name} {fill}": sim["equity"][:n + 1], f"{name} {fill} hold": bench["equity"][:n + 1]}
                if fill == prim["fill"]:
                    verdict[name] = {"passes": all(lo > 0 for lo, _ in ci.values()), "excess_per_year": ex.mean() * 252, "blocks": ci}
                    if name == "s0_v4":
                        yearly = pd.Series(ex[:n], index=day[1:].year).groupby(level=0).sum()
        pf.add_luck_and_verdict(part)
        rows += [{"prices": name, "cost": cost, "fill": fill, **r} for r in part]
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    yearly.rename("excess_log_return").to_csv(OUT / "primary_by_year.csv", index_label="year")
    (pf.START_CAPITAL * pd.DataFrame(curves, index=day)).to_parquet(OUT / "artifacts" / "equity.parquet")
    mf.write_json(OUT / "manifest.json", {
        "written_at": mf.utc_now(), "config": cfg, "config_sha256": mf.sha256_lf(CONFIG), "verdict": verdict,
        "predictions_sha256": hashlib.sha256(Path(base["predictions"]).read_bytes()).hexdigest(), "p_start": str(ctx.cfg.p_start),
        "first": str(day[0].date()), "last": str(day[-1].date()), "code_sha256": {
            f: mf.sha256_lf(Path(f)) for f in ("src/tchin/hr/after_hours.py", "src/tchin/hr/band.py", "src/tchin/evaluation/portfolio.py")},
        "scope": "development windows only; the locked period P is not used", "environment": mf.environment(), **mf.git_info()})
    print(verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
