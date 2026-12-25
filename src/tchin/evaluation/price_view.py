"""Actual close against the price each model had forecast for that day h trading days earlier (performance page).

    python -m src.tchin.evaluation.price_view        # reads the runs named in app/performance/performance.json

# REQ: SPEC-§3.2-04, PAPER-§4.3-01 (price median P_t exp(mu) in the same price definition), SPEC-§8.1-04 (no day of P)
Writes app/performance/prices/actual.json and one file per model. The page only formats these numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.tchin.evaluation import forecast as fc
from src.tchin.evaluation.backtest import load_prices
from src.tchin.evaluation.quant_report import DEFAULT_OUT, _load, clean

BENCHMARK = "hist_mean"
RANGE = 0.9  # upper quantile; the range is 10% to 90%


def targets(pred: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """One row per saved forecast: position of the target day, price median, range and the realized close."""
    d = pred.copy()
    at = close.index.get_indexer(pd.DatetimeIndex(d["date"]))
    if (at < 0).any():
        raise ValueError("a forecast day is not a trading day of the snapshot")
    d["pos"] = at + d["horizon"].to_numpy(int)
    if (d["pos"] >= len(close)).any():
        raise ValueError("a target day reaches the locked period P")  # REQ: SPEC-§8.1-04
    base, real = close.to_numpy(float)[at], close.to_numpy(float)[d["pos"]]
    known = d["y"].notna().to_numpy()
    if not np.allclose(np.log(real / base)[known], d["y"].to_numpy(float)[known], atol=1e-6):
        raise ValueError("the saved returns and the closes use different price definitions")
    df = d["df"].fillna(np.inf).clip(upper=1e6).to_numpy(float)
    d["half"] = d["scale"].to_numpy(float) * stats.t.ppf(RANGE, df)  # half width of the range in log price
    by_model = d["half"].isna().groupby(d["model"])
    if (by_model.any() & ~by_model.all()).any():
        raise ValueError("a model has a range for some forecasts only")
    d["base"], d["real"], d["median"] = base, real, base * np.exp(d["loc"].to_numpy(float))
    return d


def metrics(g: pd.DataFrame, bench: pd.DataFrame, h: int) -> dict:
    """Return metrics on the rows whose target day is in the period; days without a usable label are left out."""
    g = g[g["y"].notna()]
    b = bench.set_index("pos")["loc"].reindex(g["pos"]).to_numpy(float)
    if len(g) == 0 or not np.isfinite(b).all():
        raise ValueError("rows differ from the benchmark")
    y, loc = g["y"].to_numpy(float), g["loc"].to_numpy(float)
    d = fc.direction_metrics(y, loc, h, n_boot=1)
    up, called = y[y != 0] > 0, np.sign(loc)
    out = {"n": len(g), "r2": fc.r2_oos(y, loc, b), "up_precision": d["dir_precision_up"],
           "down_precision": d["dir_precision_down"], "n_up": int((called > 0).sum()), "n_down": int((called < 0).sum()),
           "up_rate": float(up.mean()), "down_rate": float(1 - up.mean()),
           "error": float(np.mean(np.abs(g["median"] / g["real"] - 1))),
           "error_same": float(np.mean(np.abs(g["base"] / g["real"] - 1))),
           "inside": float(np.mean(np.abs(y - loc) <= g["half"])) if g["half"].notna().all() else None}
    return {k: clean(v) for k, v in out.items()}


def build(pred: pd.DataFrame, close: pd.Series, runs: list[str]) -> tuple[dict, dict[str, dict]]:
    d = targets(pred, close)
    first = int(d["pos"].min())
    days = close.index[first:]
    year = close.index.year.to_numpy()
    actual = {"runs": runs, "dates": [str(x.date()) for x in days], "close": [round(float(v)) for v in close.iloc[first:]]}
    bench = {h: g for h, g in d[d["model"] == BENCHMARK].groupby("horizon")}
    models = {}
    for name, m in d.groupby("model", sort=False):
        out = {"horizons": {}, "metrics": {}}
        for h, g in m.groupby("horizon"):
            median, half = [None] * len(days), [None] * len(days)
            for p, v, w in zip(g["pos"] - first, g["median"], g["half"], strict=True):
                median[p], half[p] = round(float(v)), None if np.isnan(w) else round(float(w) * 1000)
            out["horizons"][str(h)] = {"median": median, "half": half}
            for period, rows in [("all", g), *((str(y), r) for y, r in g.groupby(year[g["pos"]]))]:
                out["metrics"].setdefault(period, {})[str(h)] = metrics(rows, bench[h], int(h))
        models[name] = out
    return actual, models


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--page", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    a = ap.parse_args(argv)
    runs = json.loads(a.page.read_text(encoding="utf-8"))["runs"]  # the same runs as the rest of the page
    pred, mans = _load([Path("experiments") / r for r in runs], "predictions.parquet")
    px = load_prices(a.data_root / "clean" / mans[0]["snapshot_version"], mans[0]["p_start"])
    actual, models = build(pred, px["close"], runs)
    out = a.page.parent / "prices"
    out.mkdir(exist_ok=True)
    for name, x in {"actual": actual, **models}.items():
        (out / f"{name}.json").write_text(json.dumps(x, separators=(",", ":"), allow_nan=False) + "\n",
                                          encoding="utf-8", newline="\n")
    print(f"{out}: {len(models)} models, {actual['dates'][0]} to {actual['dates'][-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
