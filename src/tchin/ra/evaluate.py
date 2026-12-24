"""Development-fold report of the RA-TCHIN stages next to the saved comparison models (RA-SPEC §10.3, §12).

    python -m src.tchin.ra.evaluate [--config configs/ra_tchin.yaml]

Comparison models are read from earlier runs and are not refit (user instruction 2026-12-24).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.tchin.evaluation import backtest
from src.tchin.evaluation.bootstrap import block_bootstrap_ci, block_len_sensitivity, hac_mean_test
from src.tchin.evaluation.forecast import directional_accuracy, mae, mcc, rmse
from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf

CRISIS = ("2008-09-01", "2009-06-30")  # robustness only; the primary result includes it
OLD = {"p0_b1_20261223T041512": ["elastic_net", "arimax", "garch_t"],
       "p0_b2_20261223T045956": ["tcn", "itransformer", "timexer"],
       "tchin_p1p3_r2": ["tchin_p1", "tchin_p2", "tchin_p3"], "tchin_hybrid_p3": ["tchin_hybrid_p3"]}
D0_MODELS = OLD["tchin_p1p3_r2"] + OLD["tchin_hybrid_p3"]
NOT_AVAILABLE = ["MLP", "DLinear", "PatchTST", "Crossformer"]  # no earlier result; excluded by the user
PREVIOUS = {"R0": "hist_mean", "R1": "R0", "R1-sparse": "R0", "R2-A": "R1", "R2-T": "R1", "R2-V": "R1"} | {
    n: "R2-A" for n in rr.VARIANTS if n.startswith("R3")}


def saved(root: Path = Path("experiments")) -> pd.DataFrame:
    parts = []
    for r, names in {**OLD, "p0_b1_20261223T041512": [*OLD["p0_b1_20261223T041512"], "hist_mean"]}.items():
        d = pd.read_parquet(root / r / "predictions.parquet")
        parts.append(d[d["model"].isin(names)])
    return pd.concat(parts, ignore_index=True)


def forecasts(out: Path, ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(all models long: model, h, fold, pos, date, y, m, mu, mu_raw; the calibrated stage rows with every column)"""
    old = saved()
    bench = old[old["model"] == "hist_mean"]
    starts = {f.fold_id: rr.bounds(f, rr.load_config())[2] for f in ctx.folds}
    pos = {d: i for i, d in enumerate(ctx.dates)}
    folds = list(range(len(ctx.folds)))
    stage = []
    for name in ["R0", *rr.VARIANTS]:
        if all(rr.paths(out, name, k)[1].exists() for k in folds):
            stage.append(rr.calibrate(rr.collect(out, name, folds), starts).assign(model=name))
    for name in D0_MODELS:
        stage.append(rr.shrink_saved(old[old["model"] == name], bench, starts, pos).assign(model=f"D0-{name}"))
    stage = pd.concat(stage, ignore_index=True)
    stage = stage[stage["y"].notna()]
    ref = bench.assign(pos=bench["date"].map(pos)).rename(columns={"horizon": "h", "loc": "m"})
    rest = old.assign(pos=old["date"].map(pos)).rename(columns={"horizon": "h", "loc": "mu"}).merge(
        ref[["h", "pos", "m"]], on=["h", "pos"])
    cols = ["model", "h", "fold", "pos", "y", "m", "mu", "mu_raw"]
    long = pd.concat([rest.assign(mu_raw=rest["mu"])[cols], stage[cols]], ignore_index=True)
    long["date"] = ctx.dates[long["pos"].to_numpy()]
    n = long.groupby(["model", "h"]).size().unstack("model")
    if not (n.nunique(axis=1) == 1).all():
        raise ValueError(f"models have different test rows:\n{n}")
    return long, stage


def precision(y: np.ndarray, call: np.ndarray, sign: int) -> float:
    """Share of the ``sign`` calls whose realized return has that sign. Forecast > 0 is an up call."""
    hit = call > 0 if sign > 0 else call <= 0
    return float(np.mean(np.sign(y[hit]) == sign)) if hit.any() else float("nan")


def clark_west(y: np.ndarray, m: np.ndarray, mu: np.ndarray, h: int) -> float:
    """One-sided p-value against the nested mean (auxiliary; assumes the nesting and HAC normality)."""
    f = (y - m) ** 2 - ((y - mu) ** 2 - (m - mu) ** 2)
    if np.allclose(f, 0):
        return float("nan")
    return float(stats.norm.sf(hac_mean_test(f, h=h)["t_stat"]))


def describe(g: pd.DataFrame, h: int) -> dict:
    y, m, mu, raw = (g[c].to_numpy(float) for c in ("y", "m", "mu", "mu_raw"))
    e2, b2 = (y - mu) ** 2, (y - m) ** 2
    d = e2 - b2
    dy, dm = y - m, mu - m  # excess over the mean: its level differs by fold and would dominate a plain slope
    moves = dm.std() > 1e-12
    slope = float((dm @ dy) / (dm @ dm)) if moves else float("nan")
    line = np.polyfit(dm, dy, 1) if moves else (np.nan, np.nan)
    folds = g.assign(e2=e2, b2=b2).groupby("fold")[["e2", "b2"]].mean()
    ratio = folds["e2"] / folds["b2"]
    calm = ~g["date"].between(*CRISIS).to_numpy()
    out = {"n": len(g), "r2": 1 - e2.sum() / b2.sum(), "r2_raw": 1 - ((y - raw) ** 2).sum() / b2.sum(),
           "mse_ratio": e2.sum() / b2.sum(), "better_folds": int((ratio < 1 - 1e-12).sum()),
           "worst_fold": int(ratio.idxmax()), "worst_fold_ratio": float(ratio.max()),
           "tail_loss_ratio": float(np.sort(e2)[-len(e2) // 20:].mean() / np.sort(b2)[-len(b2) // 20:].mean()),
           "r2_no_crisis": 1 - e2[calm].sum() / b2[calm].sum(),
           "corr": float(np.corrcoef(dm, dy)[0, 1]) if moves else float("nan"),
           "bias": float((mu - y).mean()), "slope": float(line[0]), "intercept": float(line[1]),
           "slope_origin": slope, "std_ratio": float(dm.std() / dy.std()),
           "up_precision": precision(y, mu, 1), "down_precision": precision(y, mu, -1),
           "up_share": float((y > 0).mean()), "down_share": float((y < 0).mean()),
           "up_calls": float((mu > 0).mean()), "equals_mean": float((np.abs(dm) < 1e-12).mean()),
           "mae": mae(y, mu), "rmse": rmse(y, mu), "mcc": mcc(y, mu), "sign_accuracy": directional_accuracy(y, mu)}
    if np.allclose(d, 0):
        return out | {"d_lo": 0.0, "d_hi": 0.0, "p_hac": float("nan"), "p_cw": float("nan")}
    lo, hi = block_bootstrap_ci(d, block_len=max(5, h))
    wide = block_len_sensitivity(d, lens=(max(5, h), 2 * max(5, h), 250))
    apart = np.arange(len(g)) % h == 0  # strict non-overlap sensitivity
    return out | {"d_lo": lo / b2.mean(), "d_hi": hi / b2.mean(), "p_hac": hac_mean_test(d, h=h)["p_value"],
                  "p_cw": clark_west(y, m, mu, h), "r2_nonoverlap": 1 - e2[apart].sum() / b2[apart].sum(),
                  "block_sensitivity": "; ".join(f"{k}: [{a / b2.mean():.4f}, {b / b2.mean():.4f}]"
                                                 for k, (a, b) in wide.items())}


def holm(p: pd.Series) -> pd.Series:
    ok = p.dropna().sort_values()
    adj = np.maximum.accumulate(ok.to_numpy() * np.arange(len(ok), 0, -1)).clip(max=1.0)
    return pd.Series(adj, index=ok.index).reindex(p.index)


def aggregate(long: pd.DataFrame) -> pd.DataFrame:
    """The fixed primary: equal-weight mean of the five MSE ratios, overall and per fold, and the decision."""
    # REQ: RA-SPEC-§10.3-14 — the raw forecast and the cost are reported beside the fixed decision on the calibrated one
    d = long.assign(e2=(long["y"] - long["mu"]) ** 2, b2=(long["y"] - long["m"]) ** 2,
                    r2=(long["y"] - long["mu_raw"]) ** 2)
    s = d.groupby(["model", "h"])[["e2", "b2", "r2"]].sum()
    total = (s["e2"] / s["b2"]).groupby("model").mean()
    f = d.groupby(["model", "fold", "h"])[["e2", "b2"]].sum()
    f = (f["e2"] / f["b2"]).groupby(["model", "fold"]).mean().unstack("fold")
    out = pd.DataFrame({"score": total, "better_folds": (f < 1 - 1e-12).sum(axis=1),
                        "score_raw": (s["r2"] / s["b2"]).groupby("model").mean()})
    rule = rr.load_config()["acceptance"]
    for name, prev in PREVIOUS.items():
        if name in out.index and prev in out.index:
            out.loc[name, ["previous", "vs_previous"]] = [prev, total[name] - total[prev]]
            out.loc[name, "accepted"] = bool(total[name] < rule["max_ratio_vs_hist_mean"] and total[name] < total[prev]
                                             and out.loc[name, "better_folds"] >= rule["min_better_folds"])
    return out.sort_values("score")


def money(long: pd.DataFrame, ctx, snapshot: str) -> pd.DataFrame:
    px = backtest.load_prices(Path("data/clean") / snapshot, str(ctx.cfg.p_start))
    pred = long.rename(columns={"h": "horizon", "mu": "loc"})[["model", "horizon", "date", "loc"]]
    parts = []
    for cost in (0.0, 0.0015):
        t, _ = backtest.evaluate(pred, px, cost)
        parts.append(t[["model", "horizon", "final_krw"]].assign(cost=cost))
    t = pd.concat(parts).pivot(index=["model", "horizon"], columns="cost", values="final_krw")
    hold = t.loc[("buy_and_hold", 0)]
    t.columns = ["final_krw", "final_krw_cost15bp"]
    t["vs_hold_krw"] = t["final_krw"] - hold.iloc[0]
    return t.reset_index().rename(columns={"horizon": "h"})


def schema(stage: pd.DataFrame, ctx, valid_fraction: np.ndarray, cfg_hash: str) -> pd.DataFrame:
    """The prediction record of RA-SPEC §12. scale and nu stay empty unless the probabilistic head (R4) is run."""
    dates = ctx.dates
    pos = stage["pos"].to_numpy()
    return pd.DataFrame({
        "origin": dates[pos], "cutoff_ts": (dates[pos] + pd.Timedelta(hours=18)).tz_localize("Asia/Seoul"),
        "target_end": dates[pos + stage["h"].to_numpy()], "horizon": stage["h"].to_numpy(),
        "model_id": stage["model"].to_numpy(), "fold_id": stage["fold"].to_numpy(), "seed": 0,
        "y_true": stage["y"].to_numpy(), "m_hist": stage["m"].to_numpy(), "pred_linear": stage["linear"].to_numpy(),
        "pred_chin": stage["chin"].to_numpy(), "shrink_linear": stage["lam_l"].to_numpy(),
        "shrink_chin": stage["lam_c"].to_numpy(), "mu_raw": stage["mu_raw"].to_numpy(),
        "mu_calibrated": stage["mu"].to_numpy(), "scale": np.nan, "nu": np.nan,
        "valid_fraction": valid_fraction[pos], "train_snapshot_hash": ctx.snapshot["sha256"],
        "config_hash": cfg_hash})


def write_manifest(out: Path, config: Path, cfg: dict, ctx) -> None:
    # REQ: SPEC-§9-06, PAPER-§재현성-03
    runs = {}
    for name in ["R0", *rr.VARIANTS]:
        logs = [rr.load_log(out, name, k) for k in range(len(ctx.folds)) if rr.paths(out, name, k)[1].exists()]
        if logs:
            runs[name] = {"folds": [g["fold"] for g in logs], "seconds": round(sum(g["seconds"] for g in logs), 1),
                          "config_hash": sorted({g["config_hash"] for g in logs}), "choice": [g["choice"] for g in logs]}
    mf.write_json(out / "manifest.json", {
        "written_at": mf.utc_now(), "config_file": Path(config).as_posix(), "config_file_sha256": mf.sha256_lf(config),
        "code_sha256": {p.as_posix(): mf.sha256_lf(p) for p in sorted(Path("src/tchin/ra").glob("*.py"))},
        "rules_file_sha256": mf.sha256_lf(rr.CONFIG), "config_hash": rr.config_hash(cfg), "config": cfg,
        "snapshot": ctx.snapshot, "p_start": str(ctx.cfg.p_start), "last_origin": str(ctx.dates[-1].date()),
        "seed": cfg["seed"], "runs": runs, "environment": mf.environment(),
        "scope": "development folds only; the locked period P is not used", **mf.git_info()})


def report(out: Path, config: Path = rr.DEFAULT) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = rr.load_config(config)
    ctx = rr.context(cfg)
    long, stage = forecasts(out, ctx)
    rows = [{"model": k, "h": h, **describe(g.sort_values("pos"), h)}
            for (k, h), g in long.groupby(["model", "h"], sort=False)]
    table = pd.DataFrame(rows).merge(money(long, ctx, cfg.get("price_snapshot", cfg["snapshot"])), on=["model", "h"], how="left")
    new = table["model"].isin(["R0", *rr.VARIANTS])
    table["p_holm"] = holm(table.loc[new, "p_hac"]).reindex(table.index)
    agg = aggregate(long)
    table.to_csv(out / "metrics.csv", index=False)
    agg.to_csv(out / "decision.csv")
    write_manifest(out, config, cfg, ctx)
    vf = rr.make_inputs(ctx, cfg, "cpu").stage(len(ctx.frame)).valid_fraction
    schema(stage, ctx, vf, rr.config_hash(cfg)).to_parquet(out / "predictions.parquet", index=False)
    return table, agg


def compare(folders: list[Path], out: Path) -> pd.DataFrame:
    """Every model against the historical mean, Holm-adjusted over all distinct tests of all folders, and the lasso
    variant of each folder against that of the first folders (33 groups, 22 groups)."""
    pred = {f.name: pd.read_parquet(f / "predictions.parquet") for f in folders}
    pred = {k: q[q["model_id"].isin(["R0", *rr.VARIANTS])].assign(
        e=lambda x: (x["y_true"] - x["mu_calibrated"]) ** 2, b=lambda x: (x["y_true"] - x["m_hist"]) ** 2)
        for k, q in pred.items()}
    rows, seen = [], set()

    def add(kind, model, a, b, h, d, scale):
        key = (kind, h, np.round(d, 12).tobytes())
        if not np.allclose(d, 0) and key not in seen:  # the same forecasts in two folders are one test
            seen.add(key)
            rows.append({"kind": kind, "model": model, "a": a, "b": b, "h": h, "mse_diff": d.mean() / scale,
                         "p_hac": hac_mean_test(d, h=h)["p_value"]})

    names = list(pred)
    for k, q in pred.items():
        for (m, h), g in q.sort_values("origin").groupby(["model_id", "horizon"]):
            add("vs_hist_mean", m, k, "hist_mean", h, (g["e"] - g["b"]).to_numpy(), g["b"].mean())
            for ref in names[:2]:
                if m == "R1-sparse" and names.index(k) > names.index(ref):
                    r = pred[ref].query("model_id == @m and horizon == @h").sort_values("origin")
                    if not np.array_equal(r["origin"], g["origin"]):
                        raise ValueError("different test days")
                    add("vs_other_input", m, k, ref, h, g["e"].to_numpy() - r["e"].to_numpy(), g["b"].mean())
    t = pd.DataFrame(rows)
    t["p_holm"] = t.groupby("kind")["p_hac"].transform(holm)
    t.to_csv(out, index=False)
    return t


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, help="default: the folder of the config")
    ap.add_argument("--config", type=Path, default=rr.DEFAULT)
    ap.add_argument("--compare", type=Path, nargs="+", help="result folders; writes ra_tchin_comparisons.csv")
    a = ap.parse_args(argv)
    if a.compare:
        print(compare(a.compare, rr.OUT.with_name("ra_tchin_comparisons.csv")).round(4).to_string())
        return 0
    table, agg = report(a.out or rr.default_out(a.config), a.config)
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 500)
    print(agg.round(4).to_string())
    for c in ("r2", "r2_raw", "up_precision", "down_precision", "final_krw", "corr", "std_ratio", "better_folds"):
        print(f"\n{c}\n" + table.pivot(index="model", columns="h", values=c).round(4).to_string())
    print("\nno result (excluded by the user):", ", ".join(NOT_AVAILABLE))
    return 0


if __name__ == "__main__":
    sys.exit(main())
