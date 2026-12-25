"""Where the saved 1-day R0 forecast earns: by period, and before or after the next open. Descriptive, no selection.

    python -m src.tchin.hr.timing
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.evaluation.backtest import load_prices
from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.hr.band import signal_precision

PREDICTIONS, OUT = Path("experiments/hr_chin_real/artifacts/predictions_long.parquet"), Path("experiments/r0_timing")
P_START, LATER_FOLD, BAND = "2024-12-19", 4, 0.003


def parts(px: pd.DataFrame) -> pd.DataFrame:
    """Log returns after each close: the label, its overnight and daytime parts, and the holding of the next-open trade."""
    o, c = px["open"], px["close"]
    return pd.DataFrame({"close_to_close": np.log(c.shift(-1) / c), "overnight": np.log(o.shift(-1) / c),
                         "daytime": np.log(c.shift(-1) / o.shift(-1)), "traded": np.log(o.shift(-2) / o.shift(-1))})


def slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return per unit of forecast above the historical mean, with a 20-day block interval."""
    x, y = x - x.mean(), y - y.mean()
    each = x * y / (x * x).mean()
    return float(each.mean()), *block_bootstrap_ci(each, 20)


def main() -> int:
    p = pd.read_parquet(PREDICTIONS)
    p = p[(p["model"] == "R0") & (p["h"] == 1)].dropna(subset=["y"]).sort_values("pos").assign(date=lambda d: pd.to_datetime(d["date"]))
    if p["date"].max() >= pd.Timestamp(P_START):
        raise SystemExit("the locked period is not used")
    ret = parts(load_prices(Path("data/clean/s0_v4"), P_START))
    periods = {"all": p, "first": p[p["fold"] < LATER_FOLD], "later": p[p["fold"] >= LATER_FOLD]}
    r2, moves = [], []
    for name, g in periods.items():
        base = (g["y"] - g["m"]) ** 2
        gain = (base - (g["y"] - g["mu"]) ** 2).to_numpy()
        lo, hi = block_bootstrap_ci(gain, 20)
        r2.append({"period": name, "from": g["date"].min().date(), "to": g["date"].max().date(), "r2_lo": lo / base.mean(),
                   "r2_hi": hi / base.mean(), **signal_precision(g, [BAND]).iloc[0]})
        d = g.set_index("date").join(ret).dropna(subset=list(ret))
        for k in ret:
            b, lo, hi = slope((d["mu"] - d["m"]).to_numpy(), d[k].to_numpy())
            moves.append({"period": name, "part": k, "n": len(d), "slope": b, "lo": lo, "hi": hi})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(r2).to_csv(OUT / "by_period.csv", index=False)
    pd.DataFrame(moves).to_csv(OUT / "by_part.csv", index=False)
    print(pd.DataFrame(r2).round(4).T, pd.DataFrame(moves).round(3), sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
