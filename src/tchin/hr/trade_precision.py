"""Precision on the days the fixed trading rule trades, model by model. Descriptive: saved forecasts, nothing is selected.

    python -m src.tchin.hr.trade_precision

Rule: configs/hr_chin_band.yaml, also the rule of the record page (1-day forecast, buy above +0.30%, sell below -0.30%, else
keep, filled at the next open, start in cash). Each trade is judged twice: the direction of the next day, and the trade itself
from fill to the opposite fill after cost. Chance = the same positions moved in time (circular shifts), which keeps the number
and the length of the trades.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.evaluation import portfolio as pf
from src.tchin.evaluation.backtest import load_prices
from src.tchin.hr.band import market, run
from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/hr_chin_band.yaml"), Path("experiments/trade_precision")
LONG = "experiments/hr_chin_real/artifacts/predictions_long.parquet"
SHIFTS, MIN_SHIFT = 2000, 20
# one representative per model, named before the table was computed
MODELS = {
    "R0 (RA-TCHIN linear, 22 groups)": (LONG, "R0"), "RA-TCHIN 22 groups": (LONG, "R1-sparse"),
    "RA-TCHIN 13 groups": ("experiments/ra_tchin_g13/predictions.parquet", "R1-sparse"), "HR-CHIN (R0+H1+H3)": (LONG, "R0+H1+H3"),
    "HR-CHIN 50 stocks (P0-B)": ("experiments/hr_chin_panel/artifacts/scores.parquet", "P0-B"),
    "RB-HR-CHIN (E5)": ("experiments/rb_hr_chin/artifacts/predictions.parquet", "E5"),
    "RB-HR-CHIN hierarchy": ("experiments/rb_hr_chin/artifacts/predictions.parquet", "E7-1-hier"),
    "STDF-Net (L0)": ("experiments/stdf_net/artifacts/predictions.parquet", "L0"),
    "T-CHIN P1": (LONG, "tchin_p1"), "T-CHIN P2": (LONG, "tchin_p2"), "T-CHIN P3": (LONG, "tchin_p3"), "T-CHIN Hybrid P3": (LONG, "tchin_hybrid_p3"),
    "Elastic Net": (LONG, "elastic_net"), "ARIMAX": (LONG, "arimax"), "GARCH-t": (LONG, "garch_t"),
    "LightGBM": ("experiments/p0_b1_20261223T041512/predictions.parquet", "lgbm"), "XGBoost": ("experiments/p0_b1_20261223T041512/predictions.parquet", "xgb"),
    "TCN": (LONG, "tcn"), "iTransformer": (LONG, "itransformer"), "TimeXer": (LONG, "timexer"),
}


def forecast(path: str, model: str, dates: pd.DatetimeIndex) -> np.ndarray:
    d = pd.read_parquet(path)
    d = d.rename(columns={"model_id": "model", "horizon": "h", "loc": "mu", "mu_calibrated": "mu", "target": "tg", "target_id": "tg", "origin": "date"})
    d = d[d["model"] == model]
    if "tg" in d:
        d = d[d["tg"] == "CC"]
    if "information_set" in d:
        d = d[d["information_set"] == "close"]
    if "h" in d:
        d = d[d["h"] == 1]
    if "asset_id" in d:
        d = d[d["asset_id"].astype(str) == "005930"]
    s = pd.Series(d["mu"].to_numpy(float), index=pd.DatetimeIndex(d["date"]) if "date" in d else dates[d["pos"]])
    if s.index.has_duplicates:
        raise ValueError(f"{model}: more than one forecast a day")
    return s.reindex(dates).to_numpy()


def events(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Days after whose close the position is changed: buys, sells."""
    step = np.diff(pos, prepend=0.0)
    return np.flatnonzero(step > 0), np.flatnonzero(step < 0)


def trades(pos: np.ndarray, fill: np.ndarray, cost: float) -> tuple[np.ndarray, np.ndarray]:
    """Net return of each closed purchase, and what each sale saved until the next purchase (both after two costs).

    ``fill[t]`` is the open at which a decision made after the close of t is filled. An unfinished last leg is left out.
    """
    b, s = events(pos)
    net = (1 - cost) ** 2
    k = min(len(b), len(s))
    j = min(len(s), len(b) - 1)
    return fill[s[:k]] / fill[b[:k]] * net - 1, fill[s[:max(j, 0)]] / fill[b[1:j + 1]] * net - 1


def wins(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float((x > 0).mean()) if len(x) else np.nan


def measure(pos: np.ndarray, y: np.ndarray, fill: np.ndarray, cost: float) -> dict:
    b, s = events(pos)
    gain, saved = trades(pos, fill, cost)
    see = lambda i: y[i][np.isfinite(y[i])]  # noqa: E731
    return {"buy_next_day_up": wins(see(b)), "sell_next_day_down": wins(-see(s)), "buy_win": wins(gain), "sell_win": wins(saved),
            "buy_mean": float(np.nanmean(gain)) if len(gain) else np.nan, "sell_mean": float(np.nanmean(saved)) if len(saved) else np.nan}


KEYS = ("buy_next_day_up", "sell_next_day_down", "buy_win", "sell_win", "buy_mean", "sell_mean")


def chance(pos: np.ndarray, y: np.ndarray, fill: np.ndarray, cost: float, rng: np.random.Generator) -> pd.DataFrame:
    n = len(pos)
    return pd.DataFrame([measure(np.roll(pos, k), y, fill, cost) for k in rng.integers(MIN_SHIFT, n - MIN_SHIFT, SHIFTS)])


def main() -> int:
    cfg = rr.load_config(CONFIG)
    pc = rr.load_config(Path(cfg["panel_config"]))
    ctx = rr.context(rr.load_config(Path(pc["inputs"])))
    first, dates = pc["grid"]["first_test"], pd.DatetimeIndex(ctx.dates)
    px = load_prices(Path("data/clean/s0_v4"), str(ctx.cfg.p_start)).reindex(dates).iloc[first:]
    if px.index[-1] >= pd.Timestamp(ctx.cfg.p_start):
        raise SystemExit("the locked period is not used")
    m, band, cost = market(px), cfg["round_trip"], cfg["primary"]["cost"]
    y = ctx.frame["y_h1"].to_numpy(float)[first:]
    fill = px["open"].bfill().shift(-1).to_numpy()
    rows = []
    for name, (path, key) in MODELS.items():
        mu = forecast(path, key, dates)[first:]
        pos = pf.positions(mu, band)
        b, s = events(pos)
        up, down = mu > band, mu < -band
        got, luck = measure(pos, y, fill, cost), chance(pos, y, fill, cost, np.random.default_rng(pc["seed"])) if len(s) else None
        row = {"model": name, "forecasts": int(np.isfinite(mu).sum()), "buys": len(b), "sells": len(s), **got,
               "signal_up_days": int(up.sum()), "signal_up_precision": wins(y[up & np.isfinite(y)]), "signal_down_days": int(down.sum()),
               "signal_down_precision": wins(-y[down & np.isfinite(y)]), "final_krw": pf.START_CAPITAL * run(m, pos, cost)["equity"][-1]}
        for k in KEYS if luck is not None else ():
            row |= {f"{k}_chance": luck[k].mean(), f"{k}_p": float((1 + (luck[k] >= got[k]).sum()) / (1 + luck[k].notna().sum())) if np.isfinite(got[k]) else np.nan}
        rows.append(row)
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "by_model.csv", index=False)
    base = {"share_up": wins(y[np.isfinite(y)]), "share_down": wins(-y[np.isfinite(y)]), "hold_krw": pf.START_CAPITAL * run(m, np.ones(len(y)), cost)["equity"][-1]}
    mf.write_json(OUT / "manifest.json", {"written_at": mf.utc_now(), "models": {k: list(v) for k, v in MODELS.items()}, "base": base, "shifts": SHIFTS, "seed": pc["seed"],
                                          "first": str(px.index[0].date()), "last": str(px.index[-1].date()), "p_start": str(ctx.cfg.p_start), "config_sha256": mf.sha256_lf(CONFIG),
                                          "code_sha256": mf.sha256_lf(Path("src/tchin/hr/trade_precision.py")), "scope": "development windows only; descriptive", "environment": mf.environment(), **mf.git_info()})
    pd.set_option("display.width", 260, "display.max_columns", 60)
    print(base)
    print(t[["model", "forecasts", "buys", "sells", *KEYS[:4], "signal_up_days", "signal_up_precision", "signal_down_days", "signal_down_precision", "final_krw"]].round(3).to_string(index=False))
    print(t[["model", *[f"{k}_{q}" for k in KEYS for q in ("chance", "p")], "buy_mean", "sell_mean"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
