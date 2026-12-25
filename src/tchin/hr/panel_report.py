"""Panel results: Samsung and the whole panel apart, date-level inference, exclusions (HR-SPEC §7.2, §11.1).

    python -m src.tchin.hr.panel_report
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.evaluation import backtest
from src.tchin.evaluation.bootstrap import block_bootstrap_ci, block_len_sensitivity, hac_mean_test
from src.tchin.evaluation.portfolio import rank_ic
from src.tchin.hr import audit
from src.tchin.hr.evaluate import role, saved_forecasts
from src.tchin.hr.panel import CONFIG, ETF, OUT, SAMSUNG
from src.tchin.ra import evaluate as rae
from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf

PAIRS = [("P0-A", "P0-S"), ("P0-A", "P0-M"), ("P0-B", "P0-A"), ("P1", "P0-B"), ("P0-N", "P0-B"), ("P1-H3", "P0-N"),
         ("P0-A+ETF", "P0-A"), ("P0-B+ETF", "P0-B"), ("P1+ETF", "P1"), ("P1+ETF", "P0-B+ETF")]


def by_day(d: pd.DataFrame, col: str = "mu") -> pd.DataFrame:
    """Mean scaled squared error of the forecast and of the mean per day: every day counts once."""
    q = pd.DataFrame({"pos": d["pos"], "e": ((d["y"] - d[col]) / d["scale"]) ** 2, "b": ((d["y"] - d["m"]) / d["scale"]) ** 2})
    return q.groupby("pos")[["e", "b"]].mean()


def test(diff: np.ndarray, base: float, h: int) -> dict:
    """Improvement in units of the benchmark loss (positive is better) with a date-block bootstrap and HAC."""
    # REQ: HR-SPEC-§7.2 (all stocks of a day are resampled together)
    if np.allclose(diff, 0):
        return {"gain": 0.0, "lo": 0.0, "hi": 0.0, "p_hac": np.nan}
    lo, hi = block_bootstrap_ci(diff, max(5, h))
    return {"gain": -diff.mean() / base, "lo": -hi / base, "hi": -lo / base, "p_hac": hac_mean_test(diff, h=h)["p_value"],
            "block_sensitivity": "; ".join(f"{k}: [{-b / base:.5f}, {-a / base:.5f}]" for k, (a, b) in
                                           block_len_sensitivity(diff, (max(5, h), 2 * max(5, h), 250)).items())}


def schema(p: pd.DataFrame, ctx, rc: dict) -> None:
    """The panel forecasts in the storage schema."""
    # REQ: HR-SPEC-§3 (storage schema)
    at = p["pos"].to_numpy()
    every = (ctx.dates + pd.Timedelta(hours=18)).tz_localize("Asia/Seoul")
    seen = pd.DatetimeIndex(audit.availability(ctx, rr.make_inputs(ctx, rc, "cpu"), every, rc.get("price_snapshot", rc["snapshot"])))
    own = pd.concat([pd.read_parquet(f, columns=["symbol", "trade_date", "kr_005930_close__age", "kr_005930_close__ret__mask"])
                     for f in ("data/clean/panel_v1/own.parquet", ETF)])
    own["pos"] = ctx.dates.get_indexer(pd.DatetimeIndex(own["trade_date"]))
    own = own.drop_duplicates(["symbol", "pos"]).set_index(["symbol", "pos"])
    q = own.reindex(pd.MultiIndex.from_arrays([p["asset_id"], p["pos"]]))
    man = Path("data/manifests/panel_v1_train.json")
    pd.DataFrame({
        "asset_id": p["asset_id"].astype("category"), "exchange": pd.Categorical(["KRX"] * len(p)), "size": p["size"], "model_id": p["model"].astype("category"),
        "origin_ts": ctx.dates[at], "cutoff_ts": every[at], "horizon": p["h"], "label_end_ts": ctx.dates[at + p["h"].to_numpy()],
        "feature_available_ts": seen[at], "valid_mask": q["kr_005930_close__ret__mask"].to_numpy() == 0,
        "age": q["kr_005930_close__age"].to_numpy(), "target": p["y"], "m_hist": p["m"], "mu": p["mu"], "member": p["member"],
        "universe_version": pd.Categorical([f"panel_v1:{mf.sha256_lf(man)[:12]}"] * len(p)),
        "snapshot_hash": pd.Categorical([ctx.snapshot["sha256"]] * len(p))}).to_parquet(OUT / "artifacts" / "panel_records.parquet", index=False)


def main() -> int:
    cfg = rr.load_config(CONFIG)
    rc = rr.load_config(Path(cfg["inputs"]))
    ctx = rr.context(rc)
    p = pd.read_parquet(OUT / "artifacts" / "predictions.parquet")
    more = pd.read_parquet(OUT / "artifacts" / "predictions_mains.parquet")
    etf = pd.read_parquet(OUT / "artifacts" / "predictions_etf.parquet")
    etf["model"] = etf["model"].astype(str) + "+ETF"
    p = pd.concat([p, more[more["model"] != "P0-B"], etf], ignore_index=True)
    p[["asset_id", "model"]] = p[["asset_id", "model"]].astype(str)
    # one unit for every model: P1 is fitted on residuals and carries another robust scale
    key = ["size", "h", "asset_id", "pos"]
    unit = p.loc[p["model"].isin(["P0-A", "P0-A+ETF"]), [*key, "scale"]].drop_duplicates(key)  # funds exist in the ETF run only
    p = p.drop(columns="scale").merge(unit, on=key, how="left", validate="many_to_one")
    if p["scale"].isna().any():
        raise ValueError("a forecast without a common scale")
    p["window"] = (p["pos"] - cfg["grid"]["first_test"]) // cfg["grid"]["step"]
    funds = set(cfg["panel"]["etfs"])
    schema(p, ctx, rc)
    assets = json.loads(Path("data/manifests/panel_v1_train.json").read_text(encoding="utf-8"))["assets"]
    info = pd.DataFrame(assets).T if isinstance(assets, dict) else pd.DataFrame(assets).set_index("symbol")
    chips = set(info.index[info["sector"].isin([info["sector"][SAMSUNG], info["sector"]["000660"]])])  # today's codes: robustness only
    gone = set(info.index[info["status"] == "delisted"])
    crisis = ctx.dates.slice_indexer(*rae.CRISIS)
    crisis = set(range(crisis.start, crisis.stop))
    old = saved_forecasts(ctx)
    r0 = old[old["model"] == "R0"].set_index(["h", "pos"])["mu"]
    rows, comps, stocks, sam = [], [], [], []
    for (size, h), g in p.groupby(["size", "h"]):
        fund = g["asset_id"].isin(funds)
        stock = g["member"] & ~fund
        sets = {"samsung": g["asset_id"] == SAMSUNG, "members": stock, "unseen": ~g["member"] & (g["asset_id"] != SAMSUNG), "etf": fund}
        sets |= {"members_no_chips": stock & ~g["asset_id"].isin(chips), "members_no_crisis": stock & ~g["pos"].isin(crisis),
                 "members_no_delisted": stock & ~g["asset_id"].isin(gone)}
        for name, keep in sets.items():
            if not keep.any():
                continue
            q = {m: x for m, x in g[keep].groupby("model", observed=True)}
            days = {m: by_day(x) for m, x in q.items()}
            for m, d in days.items():
                w = d.assign(window=(d.index - cfg["grid"]["first_test"]) // cfg["grid"]["step"]).groupby("window")[["e", "b"]].sum()
                ratio = w["e"] / w["b"]
                rows.append({"size": size, "h": h, "role": role(h, cfg), "group": name, "model": m, "days": len(d), "rows": len(q[m]),
                             "r2": 1 - d["e"].sum() / d["b"].sum(), "better_windows": int((ratio < 1 - 1e-12).sum()),
                             "worst_window_ratio": ratio.max(), **test((d["e"] - d["b"]).to_numpy(), d["b"].mean(), h)})
            if name in ("samsung", "members", "unseen", "etf"):
                for a, b in PAIRS:
                    if a not in days or b not in days:  # spline mains and funds are run for the primary size only
                        continue
                    comps.append({"size": size, "h": h, "group": name, "model": a, "against": b,
                                  **test((days[a]["e"] - days[b]["e"]).to_numpy(), days[a]["b"].mean(), h)})
        for m, x in g[stock].groupby("model", observed=True):  # REQ: HR-SPEC-§7.2 (results per stock)
            e = x.assign(e=(x["y"] - x["mu"]) ** 2, b=(x["y"] - x["m"]) ** 2).groupby("asset_id")[["e", "b"]].agg(["sum", "size"])
            r = 1 - e["e", "sum"] / e["b", "sum"]
            r = r[e["e", "size"] >= 250]
            y, mu = (x.pivot(index="pos", columns="asset_id", values=c) for c in ("y", "mu"))
            stocks.append({"size": size, "h": h, "model": m, "stocks": len(r), "positive": int((r > 0).sum()), "median_r2": r.median(),
                           "q10": r.quantile(0.1), "q90": r.quantile(0.9), **{f"ic_{k}": v for k, v in rank_ic(mu, y, h).items()}})
        for m, x in g[g["asset_id"] == SAMSUNG].groupby("model", observed=True):
            x = x.sort_values("pos")
            sam.append(pd.DataFrame({"model": f"{m}/{size}", "h": h, "fold": x["window"], "pos": x["pos"], "date": ctx.dates[x["pos"]],
                                     "y": x["y"], "m": x["m"], "mu": x["mu"], "mu_raw": x["mu"]}))
    sam = pd.concat([*sam, old[old["model"].isin(["R0", "hist_mean"])]], ignore_index=True)
    n = sam.groupby(["model", "h"]).size().unstack("h")
    if not (n.apply(lambda c: c.dropna().nunique()) == 1).all():
        raise ValueError(f"different Samsung days:\n{n}")
    t = pd.DataFrame([{"model": k, "h": h, **rae.describe(g.sort_values("pos"), h)} for (k, h), g in sam.groupby(["model", "h"])])
    t = t.merge(rae.money(sam, ctx, rc.get("price_snapshot", rc["snapshot"])), on=["model", "h"], how="left")
    vs = []
    for (k, h), g in sam.groupby(["model", "h"]):  # Samsung against the saved single-stock R0, same days
        g = g.sort_values("pos")
        b = r0.loc[h].reindex(g["pos"]).to_numpy()
        diff = ((g["y"] - g["mu"]) ** 2).to_numpy() - (g["y"].to_numpy() - b) ** 2
        vs.append({"model": k, "h": h, **{f"vs_r0_{a}": v for a, v in test(diff, float(((g["y"] - g["m"]) ** 2).mean()), h).items()}})
    t = t.merge(pd.DataFrame(vs), on=["model", "h"])
    q = t["h"].eq(1) & ~t["model"].isin(["R0", "hist_mean"])
    t.loc[q, "p_holm"] = rae.holm(t.loc[q, "p_hac"])
    px = backtest.load_prices(Path("data/clean") / rc.get("price_snapshot", rc["snapshot"]), str(ctx.cfg.p_start))
    pred = sam.rename(columns={"h": "horizon", "mu": "loc"})[["model", "horizon", "date", "loc"]]
    pd.concat([backtest.evaluate(pred, px, c)[0].assign(cost_per_side=c) for c in (0.0, 0.0015)]).to_csv(OUT / "samsung_trading.csv", index=False)
    out = {"groups": pd.DataFrame(rows), "comparisons": pd.DataFrame(comps), "stocks": pd.DataFrame(stocks), "samsung": t}
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 500)
    for k, d in out.items():
        d.to_csv(OUT / f"{k}.csv", index=False)
    print(out["groups"].pivot(index=["size", "group", "model"], columns="h", values="r2").round(4).to_string())
    print(out["comparisons"].query("h == 1").drop(columns="block_sensitivity").round(5).to_string())
    print(out["stocks"].round(4).to_string())
    for c in ("r2", "vs_r0_gain", "vs_r0_p_hac", "better_folds", "up_precision", "down_precision", "final_krw", "final_krw_cost15bp"):
        print(f"\n{c}\n" + t.pivot(index="model", columns="h", values=c).round(4).to_string())
    print("chips", len(chips), "delisted", len(gone))
    mf.write_json(OUT / "manifest.json", {
        "written_at": mf.utc_now(), "config_file_sha256": mf.sha256_lf(CONFIG), "config": cfg, "snapshot": ctx.snapshot,
        "panel_manifest_sha256": mf.sha256_lf(Path("data/manifests/panel_v1_train.json")), "p_start": str(ctx.cfg.p_start),
        "last_origin": str(ctx.dates[-1].date()), "code_sha256": {
            q.as_posix(): mf.sha256_lf(q) for q in sorted(Path("src/tchin/hr").glob("*.py"))}, "seed": cfg["seed"],
        "scope": "development windows only; the locked period P is not used", "environment": mf.environment(), **mf.git_info()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
