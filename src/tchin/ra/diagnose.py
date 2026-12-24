"""Stage 0 and Stage 1 reports: basis projection, historical-mean variants, planted-signal recovery (RA-SPEC §10).

    python -m src.tchin.ra.diagnose basis anchor
    python -m src.tchin.ra.diagnose synthetic --out experiments/ra_tchin_synthetic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.ra import run as rr
from src.tchin.ra.basis import projection_check
from src.tchin.ra.features import TARGET, Inputs, anchor
from src.tchin.ra.synthetic import JUDGED, make_tasks, recovery


def basis_check(ctx, cfg: dict) -> pd.DataFrame:
    """Can the lag coordinates reproduce the exact (raw) recent 5-day return? Train and holdout, per fold and R.

    Model inputs are winsorized, so the raw return is also compared after the same winsorization ("clipped").
    """
    inp = Inputs(ctx.frame, ctx.feature_columns, cfg["lookback"], "cpu")
    r = ctx.frame[TARGET].to_numpy(float).copy()
    r[ctx.frame[TARGET + "__mask"].to_numpy(float) > 0] = np.nan
    rows = []
    for f in ctx.folds:
        _, _, c0, e = rr.bounds(f, cfg)
        data, at = inp.stage(c0), np.arange(len(r))
        train, hold = (at >= cfg["lookback"] - 1) & (at < c0), (at >= c0) & (at < e)
        lo, hi = np.nanquantile(r[:c0], [0.005, 0.995])
        for name, x in (("raw", r), ("clipped", np.clip(r, lo, hi))):
            exact = pd.Series(x).rolling(5, min_periods=5).sum().to_numpy()
            for k in (4, 8):
                rows.append({"fold": f.fold_id, "R": k, "target": name,
                             **projection_check(data.u[k][:, 0].double().numpy(), exact, train, hold)})
    return pd.DataFrame(rows)


def anchor_variants(ctx, cfg: dict) -> pd.DataFrame:
    """The served mean (frozen per fold, the existing definition) against daily expanding and rolling means."""
    # REQ: RA-SPEC-§4
    rows = []
    span = slice(rr.bounds(ctx.folds[0], cfg)[2], None)
    for t in rr.real_tasks(ctx):
        frozen = np.full(len(t.y), np.nan)
        for f in ctx.folds:
            _, _, c0, e = rr.bounds(f, cfg)
            frozen[c0:e] = np.nanmean(t.y[: c0 - t.h])
        y = t.y[span]
        ok = np.isfinite(y)
        base = ((y - frozen[span])[ok] ** 2).sum()
        row = {"h": t.h, "zero_return": 1 - (y[ok] ** 2).sum() / base,
               "expanding_daily": 1 - ((y - anchor(t.y, t.h)[span])[ok] ** 2).sum() / base}
        for w in (500, 1250, 2500):
            row[f"rolling_{w}"] = 1 - ((y - anchor(t.y, t.h, 250, w)[span])[ok] ** 2).sum() / base
        rows.append(row)
    return pd.DataFrame(rows)


def synthetic_report(ctx, cfg: dict, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(recovery table, the fixed judgement per model)"""
    folds = cfg["synthetic"]["folds"]
    truth = make_tasks(Inputs(ctx.frame, ctx.feature_columns, cfg["lookback"], "cpu"), cfg)[1]
    starts = {f.fold_id: rr.bounds(f, cfg)[2] for f in ctx.folds}
    tables = []
    for name in ["R0", *rr.VARIANTS]:
        if all(rr.paths(out, name, k)[1].exists() for k in folds):
            tables.append(recovery(rr.calibrate(rr.collect(out, name, folds), starts), truth).assign(model=name))
    t = pd.concat(tables, ignore_index=True)
    at3 = t[(t["rho"] == 0.03) & t["signal"].isin(JUDGED)].groupby("model")["recovery_cal"].median()
    null = t[t["rho"] == 0].set_index("model")
    j = pd.DataFrame({"recovery_at_3pct": at3, "null_r2_raw": null["r2_raw"], "null_r2_cal": null["r2_cal"],
                      "null_lam_l": null["lam_l"], "null_lam_c": null["lam_c"]})
    j["passes_recovery"] = j["recovery_at_3pct"] >= cfg["synthetic"]["min_recovery_at_3pct"]
    return t, j


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="+", choices=["basis", "anchor", "synthetic"])
    ap.add_argument("--out", type=Path, default=rr.OUT)
    a = ap.parse_args(argv)
    cfg = rr.load_config()
    ctx = rr.context(cfg)
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 200)
    if "basis" in a.what:
        t = basis_check(ctx, cfg)
        t.to_csv(a.out / "basis_check.csv", index=False)
        print(t.groupby(["target", "R"])[["train_r2", "holdout_r2", "holdout_amplitude"]].agg(["median", "min"]).round(4))
    if "anchor" in a.what:
        t = anchor_variants(ctx, cfg)
        t.to_csv(a.out / "anchor_variants.csv", index=False)
        print("R2 against the frozen historical mean\n", t.round(4).to_string(index=False))
    if "synthetic" in a.what:
        t, j = synthetic_report(ctx, cfg, a.out)
        t.to_csv(a.out / "recovery.csv", index=False)
        j.to_csv(a.out / "judgement.csv")
        print(t.pivot_table(index=["signal", "rho"], columns="model", values="recovery_cal").round(3).to_string())
        print(j.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
