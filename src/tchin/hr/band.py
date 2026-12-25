"""Trading one stock only when the saved forecast exceeds the cost of trading (HR-SPEC §2 trading apart from the mean, §11).

    python -m src.tchin.hr.band

Rule, costs and the judged case are fixed in configs/hr_chin_band.yaml. Research evaluation, not an order path.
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
from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/hr_chin_band.yaml"), Path("experiments/hr_chin_band")


def positions(mu: np.ndarray, band: float, held: bool = False) -> np.ndarray:
    """0/1 after each close: 1 above +band, 0 below -band, otherwise as before. NaN forecast keeps the position."""
    out, now = np.empty(len(mu)), float(held)
    for t, x in enumerate(mu):
        now = 1.0 if x > band else 0.0 if x < -band else now
        out[t] = now
    return out


def signal_precision(g: pd.DataFrame, bands: list[float]) -> pd.DataFrame:
    """How often the return went the forecast way on the days beyond each band; ``g`` has mu, m (historical mean) and y."""
    out = []
    for b in bands:
        up, down = g[g["mu"] > b], g[g["mu"] < -b]
        out.append({"band": b, "up_days": len(up), "up_precision": (up["y"] > 0).mean(), "up_mean_return": up["y"].mean(),
                    "down_days": len(down), "down_precision": (down["y"] < 0).mean(), "down_mean_return": down["y"].mean(),
                    "all_days": len(g), "share_up": (g["y"] > 0).mean(), "share_down": (g["y"] < 0).mean(),
                    "r2": 1 - ((g["y"] - g["mu"]) ** 2).sum() / ((g["y"] - g["m"]) ** 2).sum()})
    return pd.DataFrame(out)


def market(px: pd.DataFrame) -> pf.Market:
    return pf.make_market(px[["open"]].set_axis(["005930"], axis=1),
                          px[["close"]].where(px["open"].notna().to_numpy()[:, None]).set_axis(["005930"], axis=1))


def run(m: pf.Market, pos: np.ndarray, cost: float) -> dict:
    return pf.simulate(m, pos[:, None], 1, cost)


def main() -> int:
    cfg = rr.load_config(CONFIG)
    pc = rr.load_config(Path(cfg["panel_config"]))
    ctx = rr.context(rr.load_config(Path(pc["inputs"])))
    first, dates = pc["grid"]["first_test"], pd.DatetimeIndex(ctx.dates)
    px = load_prices(Path("data/clean/s0_v4"), str(ctx.cfg.p_start)).reindex(dates)
    nv = pd.read_parquet(cfg["sensitivity"]["prices"]).set_index("trade_date")
    nv = nv[nv["volume"] > 0].reindex(dates)
    fixed = px.assign(open=nv["open"].fillna(px["open"]), close=nv["close"].fillna(px["close"]))
    markets = {"s0_v4": market(px.iloc[first:]), "naver": market(fixed.iloc[first:])}
    p = pd.read_parquet(cfg["predictions"])
    year = dates[first:].year.to_numpy()

    def forecast(model: str, h: int) -> np.ndarray:
        g = p[(p["model"] == model) & (p["h"] == h)]
        a = np.full(len(dates), np.nan)
        a[g["pos"]] = g["mu"]
        return a[first:]

    prim, trip, half = cfg["primary"], cfg["round_trip"], 8 * pc["grid"]["step"]
    hold = np.ones(len(year))
    rows, curves, verdict = [], {}, {}
    for prices, m in markets.items():
        for cost in cfg["costs_per_side"]:
            held = run(m, hold, cost)
            bench = held["equity"]
            part = [{"model": "hold", "h": 0, "multiple": 0.0, "start_held": True, "trades": 0, **pf.summarize(held, bench, 1)}]
            for model, h, k, start in itertools.product(cfg["grid"]["models"], cfg["grid"]["horizons"], cfg["grid"]["multiples"], (False, True)):
                pos = positions(forecast(model, h), k * trip, start)
                sim = run(m, pos, cost)
                ex = np.diff(np.log(sim["equity"])) - np.diff(np.log(bench))
                lo, hi = block_bootstrap_ci(ex, 20)
                by_year = pd.Series(ex, index=year[1:]).groupby(level=0).sum()
                part.append({"model": model, "h": h, "multiple": k, "start_held": start,
                             "trades": int(np.abs(np.diff(pos, prepend=float(start))).sum()),
                             "excess": ex.mean() * 252, "excess_lo": lo * 252, "excess_hi": hi * 252,
                             "excess_first8": ex[:half].mean() * 252, "excess_last9": ex[half:].mean() * 252,
                             "years_ahead": int((by_year > 0).sum()), "years": len(by_year), **pf.summarize(sim, bench, 1)})
                if not start and (model, h, k, cost) == (prim["model"], prim["horizon"], prim["multiple"], prim["cost"]):
                    curves |= {prices: pf.START_CAPITAL * sim["equity"], f"{prices} hold": pf.START_CAPITAL * bench}
                    verdict[prices] = {"passes": bool(lo > 0), "excess_per_year": ex.mean() * 252,
                                       "blocks": {b: [x * 252 for x in block_bootstrap_ci(ex, b)] for b in cfg["sensitivity"]["blocks"]}}
                    yearly = by_year.rename("excess_log_return").to_frame().assign(
                        share_held=pd.Series(pos[:-1], index=year[1:]).groupby(level=0).mean())
                    if prices == "s0_v4":
                        yearly_main = yearly
            pf.add_luck_and_verdict(part)
            rows += [{"prices": prices, "cost": cost, **r} for r in part]
    t = pd.DataFrame(rows)
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "results.csv", index=False)
    yearly_main.to_csv(OUT / "primary_by_year.csv", index_label="year")
    signals = pd.concat([signal_precision(p[(p["model"] == k) & (p["h"] == h)], [x * trip for x in cfg["grid"]["multiples"]]).assign(model=k, h=h)
                         for k in cfg["grid"]["models"] for h in cfg["grid"]["horizons"]])
    signals.to_csv(OUT / "signals.csv", index=False)
    pd.DataFrame(curves, index=dates[first:]).to_parquet(OUT / "artifacts" / "equity.parquet")
    mf.write_json(OUT / "manifest.json", {
        "written_at": mf.utc_now(), "config": cfg, "config_sha256": mf.sha256_lf(CONFIG), "verdict": verdict,
        "predictions_sha256": hashlib.sha256(Path(cfg["predictions"]).read_bytes()).hexdigest(), "p_start": str(ctx.cfg.p_start),
        "first": str(dates[first].date()), "last": str(dates[-1].date()), "code_sha256": {
            q: mf.sha256_lf(Path(q)) for q in ("src/tchin/hr/band.py", "src/tchin/evaluation/portfolio.py")},
        "scope": "development windows only; the locked period P is not used", "environment": mf.environment(), **mf.git_info()})
    print(verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
