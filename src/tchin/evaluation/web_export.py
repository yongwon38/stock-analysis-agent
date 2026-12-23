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
from src.tchin.evaluation.backtest import evaluate, load_prices

DEFAULT_OUT = Path("app/performance/performance.json")
BENCHMARK = "hist_mean"


def _clean(v):
    if isinstance(v, float):
        return None if math.isnan(v) else float(f"{v:.6g}")
    return v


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
    curves: dict = {}
    px = load_prices(data_root / "clean" / mans[0]["snapshot_version"], mans[0]["p_start"])
    profit, info = evaluate(pred, px, curves=curves)
    profit = profit.set_index(["model", "horizon"])
    rows = []
    for (m, h), g in pred.groupby(["model", "horizon"], sort=False):
        b = pred[(pred["model"] == BENCHMARK) & (pred["horizon"] == h)]
        if not (g["date"].to_numpy() == b["date"].to_numpy()).all():
            raise ValueError(f"{m} h={h}: rows differ from the benchmark")
        rows.append({"model": m, "horizon": int(h),
                     "r2_oos": fc.r2_oos(g["y"].to_numpy(), g["loc"].to_numpy(), b["loc"].to_numpy()),
                     **fc.direction_metrics(g["y"], g["loc"], int(h)), **profit.loc[(m, h)].to_dict()})
    idx = next(iter(curves.values())).index
    month_end = pd.Series(idx, index=idx).groupby(idx.to_period("M")).last()
    points = pd.DatetimeIndex([idx[0], *month_end]).unique()
    return {
        "runs": [m["run_id"] for m in mans], "snapshot": mans[0]["snapshot_version"],
        "forecast_period": [str(pred["date"].min().date()), str(pred["date"].max().date())],
        "simulation": info, "horizons": sorted(int(h) for h in pred["horizon"].unique()),
        "buy_and_hold": {k: _clean(v) for k, v in profit.loc[("buy_and_hold", 0)].to_dict().items()},
        "rows": [{k: _clean(v) for k, v in r.items()} for r in rows],
        "curve_dates": [str(d.date()) for d in points],
        "curves": {f"{m}|{h}": [round(float(v)) for v in s.loc[points]] for (m, h), s in curves.items()},
    }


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
    print(f"{a.out}: {len(out['rows'])} rows from {out['runs']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
