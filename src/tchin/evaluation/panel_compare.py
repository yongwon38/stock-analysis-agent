"""Accuracy tables of panel runs from their saved forecasts: every stock group, and the target against single-stock runs.

    python -m src.tchin.evaluation.panel_compare --single experiments/<run> --panel experiments/<run> ... --out-dir <dir>

# REQ: PAPER-§7.2-05, SPEC-§8.1-05, SPEC-§8.1-08, SPEC-§8.1-09, SPEC-§7-05, PAPER-§2.3-04
Intervals resample blocks of days, so the stocks of one day stay together. Losses below 0 favour the first model.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.tchin.evaluation import bootstrap as bs
from src.tchin.evaluation import calibration as cal
from src.tchin.evaluation import forecast as fc
from src.tchin.evaluation.quant_report import _load

BLOCKS = (5, 20, 60, 120)


def row_nll(y, loc, scale, df) -> np.ndarray:
    df = np.asarray(df, float)
    z = (np.asarray(y, float) - loc) / scale
    lp = np.where(np.isfinite(df), stats.t.logpdf(z, np.where(np.isfinite(df), df, 5.0)), stats.norm.logpdf(z))
    return np.asarray(np.log(scale) - lp)


def day_interval(diff: pd.Series, dates, h: int, name: str) -> dict:
    """Mean over days of the cross-sectional mean, its interval, and the interval for other block lengths."""
    daily = diff.groupby(np.asarray(dates)).mean().sort_index().to_numpy()
    lo, hi = bs.block_bootstrap_ci(daily, max(5, h))
    out = {name: float(daily.mean()), f"{name}_lo": lo, f"{name}_hi": hi}
    for b, (l, u) in bs.block_len_sensitivity(daily, BLOCKS).items():
        out |= {f"{name}_lo_b{b}": l, f"{name}_hi_b{b}": u}
    return out


def accuracy(rows: pd.DataFrame) -> pd.DataFrame:
    """Per model, horizon and stock group against each stock's own past distribution."""
    out = []
    rows = rows[np.isfinite(rows["y"])]
    for (m, h, g), r in rows.groupby(["model", "horizon", "group"], sort=True, observed=True):
        h, y = int(h), r["y"].to_numpy()
        d = cal.Dist("t", r["loc"].to_numpy(), r["scale"].to_numpy(), r["df"].to_numpy())
        base = row_nll(y, r["bench_loc"], r["bench_scale"], r["bench_df"])
        own = row_nll(y, r["loc"], r["scale"], r["df"])
        days = np.sort(r["date"].unique())
        thin = r[r["date"].isin(bs.non_overlapping_subsample(days, h))]
        point = {}
        for tag, x in (("", r), ("_nonoverlap", thin)):
            yy, loc = x["y"].to_numpy(), x["loc"].to_numpy()
            point |= {f"r2_oos{tag}": fc.r2_oos(yy, loc, x["bench_loc"].to_numpy()), f"mae{tag}": fc.mae(yy, loc),
                      f"rmse{tag}": fc.rmse(yy, loc), f"directional_accuracy{tag}": fc.directional_accuracy(yy, loc),
                      f"mcc{tag}": fc.mcc(yy, loc), f"direction_excluded{tag}": fc.direction_excluded_count(yy, loc)}
        out.append({"model": m, "horizon": h, "group": g, "n": len(r), "n_stocks": r["symbol"].nunique(),
                    "n_days": len(days), **point, "nll": own.mean(), "crps": cal.crps(y, d),
                    **{f"coverage_{lv * 100:.0f}": v for lv, v in cal.coverage(y, d).items()},
                    "pit_ks_stat": float(stats.kstest(cal.pit(y, d), "uniform").statistic),
                    **day_interval(pd.Series(own - base), r["date"], h, "nll_diff")})
    return pd.DataFrame(out)


def single_vs_panel(single: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """The target's losses, panel minus the single-stock model of the same stage, on exactly the same days."""
    out = []
    for (m, h), p in panel.groupby(["model", "horizon"], sort=True):
        s = single[(single["model"] == re.sub(r"_n\d+$", "", m)) & (single["horizon"] == h)]
        j = p.merge(s, on="date", suffixes=("", "_s"), validate="one_to_one")
        if len(j) != len(p) or len(j) != len(s) or not np.allclose(j["y"], j["y_s"], atol=1e-6):
            raise ValueError(f"{m} h={h}: the two runs do not cover the same labels")
        own, other = (row_nll(j["y"], j[f"loc{t}"], j[f"scale{t}"], j[f"df{t}"].fillna(np.inf)) for t in ("", "_s"))
        se = (j["y"] - j["loc"]) ** 2 - (j["y"] - j["loc_s"]) ** 2
        out.append({"model": m, "horizon": int(h), "n_days": len(j),
                    "r2_vs_single": fc.r2_oos(j["y"], j["loc"], j["loc_s"]),
                    **day_interval(pd.Series(own - other), j["date"], int(h), "nll_diff"),
                    **day_interval(se, j["date"], int(h), "se_diff")})
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Accuracy of panel runs by stock group and against single-stock runs")
    ap.add_argument("--single", nargs="+", type=Path, required=True)
    ap.add_argument("--panel", nargs="+", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    single, _ = _load(a.single, "predictions.parquet")
    target, _ = _load(a.panel, "predictions.parquet")
    _load([*a.single, *a.panel], "predictions.parquet")  # same snapshot and locked period
    target = target[target["model"].str.contains(r"_n\d+$")]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    single_vs_panel(single, target).to_csv(a.out_dir / "single_vs_panel.csv", index=False)
    accuracy(_load(a.panel, "panel_predictions.parquet")[0]).to_csv(a.out_dir / "panel_accuracy.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
