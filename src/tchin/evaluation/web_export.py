"""Write the performance page's data file from saved run predictions (pre-P only).

    python -m src.tchin.evaluation.web_export experiments/<run> [experiments/<run> ...]

Every figure on the page comes from this file; the page itself computes nothing but formatting.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

from src.tchin.evaluation import forecast as fc
from src.tchin.evaluation.backtest import evaluate, evaluate_year, load_prices

DEFAULT_OUT = Path("app/performance/performance.json")
BENCHMARK = "hist_mean"
ROW_KEYS = ("model", "horizon", "final_krw", "cagr", "max_drawdown", "n_trades", "excess_ci_lo", "excess_ci_hi",
            "dir_hit_rate", "dir_always_up_rate", "dir_precision_up", "dir_hit_rate_when_down", "r2_oos")


def _clean(v):
    if isinstance(v, float):
        return None if math.isnan(v) else float(f"{v:.6g}")
    return v


def _period(pred: pd.DataFrame, profit: pd.DataFrame, info: dict, curves: dict, year: int | None) -> dict:
    """One selectable period of the page. A single year carries no interval: too few independent blocks."""
    profit = profit.set_index(["model", "horizon"])
    rows = []
    for (m, h), g in pred.groupby(["model", "horizon"], sort=False):
        if (m, h) not in profit.index:
            continue
        b = pred[(pred["model"] == BENCHMARK) & (pred["horizon"] == h)]
        if not (g["date"].to_numpy() == b["date"].to_numpy()).all():
            raise ValueError(f"{m} h={h}: rows differ from the benchmark")
        r = {"model": m, "horizon": int(h),
             "r2_oos": fc.r2_oos(g["y"].to_numpy(), g["loc"].to_numpy(), b["loc"].to_numpy()),
             **fc.direction_metrics(g["y"], g["loc"], int(h)), **profit.loc[(m, h)].to_dict()}
        rows.append({k: _clean(r[k]) for k in ROW_KEYS if year is None or not k.startswith("excess")})
    idx = next(iter(curves.values())).index
    if year is None:
        points = pd.DatetimeIndex([idx[0], *pd.Series(idx, index=idx).groupby(idx.to_period("M")).last()]).unique()
    else:
        points = idx[::5].union(idx[-1:])
    return {"id": "all" if year is None else str(year), "simulation": info,
            "horizons": sorted({r["horizon"] for r in rows}),
            "buy_and_hold": {k: _clean(profit.loc[("buy_and_hold", 0)][k]) for k in ("final_krw", "cagr", "max_drawdown")},
            "rows": rows, "curve_dates": [str(d.date()) for d in points],
            "curves": {f"{m}|{h}": [round(float(v), -3) for v in s.loc[points]] for (m, h), s in curves.items()}}


def build(run_dirs: list[Path], data_root: Path) -> dict:
    mans = [json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in run_dirs]
    if len({(m["snapshot_sha256"], m["p_start"]) for m in mans}) != 1:
        raise ValueError("runs use different snapshots or P boundaries; they are not comparable")
    frames = []
    seen: set[str] = set()
    for d in run_dirs:  # the benchmark is in every run; keep its first copy
        p = pd.read_parquet(d / "predictions.parquet")
        frames.append(p[~p["model"].isin(seen)])
        seen |= set(p["model"])
    pred = pd.concat(frames, ignore_index=True).sort_values(["model", "horizon", "date"], kind="mergesort")
    if (pd.DatetimeIndex(pred["date"]) >= pd.Timestamp(mans[0]["p_start"])).any():
        raise ValueError("predictions reach the locked period P")  # REQ: SPEC-§8.1-04
    px = load_prices(data_root / "clean" / mans[0]["snapshot_version"], mans[0]["p_start"])
    curves: dict = {}
    periods = [_period(pred, *evaluate(pred, px, curves=curves), curves, None)]
    dates = pd.DatetimeIndex(pred["date"])
    for year in range(dates.max().year, dates.min().year, -1):  # the first year is partial
        curves = {}
        table, info = evaluate_year(pred, px, year, curves)
        periods.append(_period(pred[dates.year == year], table, info, curves, year))
    return {"runs": [m["run_id"] for m in mans], "snapshot": mans[0]["snapshot_version"],
            "locked_from": mans[0]["p_start"],
            "forecast_period": [str(dates.min().date()), str(dates.max().date())], "periods": periods}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export the performance page data")
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    out = build(a.runs, a.data_root)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
                     encoding="utf-8", newline="\n")
    print(f"{a.out}: {len(out['periods'])} periods from {out['runs']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
