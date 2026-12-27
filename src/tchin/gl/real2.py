"""Realized 20-day relative returns for the second GL-CHIN attempt; called by ``run2`` after the synthetic gates hold.

Judgement and money rules: configs/gl_chin.yaml. Finished windows are kept.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from src.tchin.evaluation import portfolio as pf
from src.tchin.evaluation.bootstrap import hac_mean_test
from src.tchin.gl import fixed as fx
from src.tchin.gl import run as g1
from src.tchin.gl.data import Data, relative_target
from src.tchin.train import manifest as mf


def calls(f: np.ndarray, y: np.ndarray, ret: np.ndarray) -> dict:
    """R2 against zero and precision: does a stock forecast above the mean of the day end above it?"""
    ok = np.isfinite(f) & np.isfinite(y)
    f, y, r = f[ok], y[ok], ret[ok]
    up, down = f > 0, f < 0
    share = lambda a: float(a.mean()) if len(a) else np.nan  # noqa: E731
    return {"n": int(ok.sum()), "r2": 1 - ((y - f) ** 2).sum() / (y**2).sum(), "up_calls": int(up.sum()), "up_precision": share(y[up] > 0), "up_share": share(y > 0),
            "down_calls": int(down.sum()), "down_precision": share(y[down] < 0), "down_share": share(y < 0), "rose_after_up": share(r[up] > 0),
            "fell_after_down": share(r[down] < 0), "rose": share(r > 0)}


def picked(grid: np.ndarray, y: np.ndarray, ret: np.ndarray, count: int) -> dict:
    """The ``count`` best and worst forecasts of every day."""
    top, low = [], []
    for t in range(len(grid)):
        at = np.flatnonzero(np.isfinite(grid[t]) & np.isfinite(y[t]))
        if len(at) < 2 * count or np.ptp(grid[t, at]) == 0:
            continue
        o = at[np.argsort(-grid[t, at], kind="stable")]
        top.append(np.column_stack([y[t, o[:count]], ret[t, o[:count]]]))
        low.append(np.column_stack([y[t, o[-count:]], ret[t, o[-count:]]]))
    a, b = np.concatenate(top), np.concatenate(low)
    return {"days": len(top), "top_beats_mean": (a[:, 0] > 0).mean(), "top_rose": (a[:, 1] > 0).mean(), "low_below_mean": (b[:, 0] < 0).mean(), "low_fell": (b[:, 1] < 0).mean()}


def real(d: Data, c: dict, base: dict, device) -> dict:
    from src.tchin.gl.run2 import CONFIG, OUT, compare, stamp, window

    rel_cfg, w0 = base["targets"]["relative"], base["window"]
    rel = relative_target(d, rel_cfg["clip"], base["exclude"])
    y, w, tab, key, s = d.rows(rel), fx.Windows(d, c), g1.Table(d, base), mf.sha256_lf(CONFIG), d.store
    full = np.arange(len(s.day)) - s.start[s.stock] >= base["inputs"]["lookback"] - 1
    samsung = full & (s.stock == s.target)
    models = {"ridge": "ridge", "lgbm": "lgbm", "main_only": "chin_main", "fixed": "fixed", "chin": "chin"}
    F, logs, art = {m: np.full(len(y), np.nan) for m in models.values()}, {}, OUT / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    for k in range(len(range(w0["first_test"], len(d.dates), w0["step"]))):
        npz, js = art / f"real_{k:02d}.npz", art / f"real_{k:02d}.json"
        if not js.exists() or json.loads(js.read_text(encoding="utf-8"))["config"] != key:
            t0 = time.perf_counter()
            f, log = window(d, w, y[:, None], rel_cfg["purge"], k, c, base, device, samsung)
            f = {m: v[:, 0] for m, v in f.items()} | compare(d, tab, y, rel_cfg["purge"], k, base)
            rows = np.flatnonzero(np.isfinite(f["chin"]))
            np.savez_compressed(npz, rows=rows, **{m: v[rows] for m, v in f.items()})
            js.write_text(json.dumps({"config": key, "log": log[0], "seconds": time.perf_counter() - t0}), encoding="utf-8")
        logs[k], z = json.loads(js.read_text(encoding="utf-8")), np.load(npz)
        for m, name in models.items():
            F[name][z["rows"]] = z[m]
        print("window", k, round(logs[k]["seconds"]), "s", flush=True)

    first, half, use = w0["first_test"], 8 * w0["step"], g1.members(d, base)
    grid = {m: d.grid(np.arange(len(v)), np.where(use, v, np.nan)) for m, v in F.items()}
    seen = np.where(np.isfinite(rel), d.ret, np.nan)[first:]
    ic = {m: g1.daily_ic(a[first:], seen) for m, a in grid.items()}
    verdict = g1.judge({m: ic[m] for m in ("ridge", "lgbm", "chin_main", "chin")}, half)
    big = d.grid(np.arange(len(s.day)), np.where(s.rank_train <= 50, 1.0, np.nan))[first:]
    table = []
    for m, x in ic.items():
        x50 = g1.daily_ic(grid[m][first:], np.where(np.isfinite(big), seen, np.nan))
        table += [{"model": m, "part": p, "rank_ic": np.nanmean(v), "t": hac_mean_test(v, h=21)["t_stat"] if np.nanstd(v) > 0 else np.nan, "days": int(np.isfinite(v).sum())}
                  for p, v in {"all": x, "first8": x[:half], "last9": x[half:], "50 largest": x50}.items()]
    cash = g1.money(d, grid, first, base)
    q = cash[(cash["model"] == "chin") & (cash["cost"] == base["money"]["judged_cost"])].iloc[0]
    verdict["money"] = {"over_all_members": bool(q["excess_lo"] > 0), "profit": bool(q["final_krw"] > pf.START_CAPITAL)}

    # Samsung was never trained on: its return against the members of the day, in the same unit
    j = d.market.symbols.index(base["exclude"][0])
    x = np.where(np.isfinite(rel), d.ret, np.nan)
    with np.errstate(invalid="ignore"):
        sam = np.clip((d.ret[:, j] - np.nanmean(x, 1)) / np.nanstd(x, 1), -rel_cfg["clip"], rel_cfg["clip"])
    rows = np.flatnonzero(samsung & (s.day >= first))
    score, choice = [], []
    for m in ("chin_main", "fixed", "chin", "ridge", "lgbm"):
        score.append({"group": "members", "model": m, **calls(grid[m][first:].ravel(), rel[first:].ravel(), d.ret[first:].ravel())})
        choice.append({"model": m, **picked(grid[m][first:], rel[first:], d.ret[first:], base["money"]["picks"])})
        if m in ("chin_main", "fixed", "chin"):
            v, t = F[m][rows], s.day[rows]
            ok = np.isfinite(v) & np.isfinite(sam[t])
            score.append({"group": "samsung", "model": m, **calls(v, sam[t], d.ret[t, j]), "correlation": np.corrcoef(v[ok], sam[t][ok])[0, 1] if v[ok].std() > 0 else 0.0})
    pd.DataFrame(ic, index=d.dates[first:]).to_csv(OUT / "daily_rank_ic.csv", index_label="date")
    out = {"rank_ic": pd.DataFrame(table), "portfolios": cash, "calls": pd.DataFrame(score), "picks": pd.DataFrame(choice)}
    for name, t in out.items():
        t.to_csv(OUT / f"{name}.csv", index=False)
    mf.write_json(OUT / "manifest.json", {"verdict": verdict, "logs": logs, "first": str(d.dates[first].date()), "last": str(d.dates[-1].date()), **stamp(c, base)})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
    for name, t in out.items():
        print(name, "\n", t.round(4).to_string(index=False))
    print(json.dumps(verdict, indent=1))
    return verdict
