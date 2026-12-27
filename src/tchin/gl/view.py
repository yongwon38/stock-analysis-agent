"""The look at 2025-2026 decided by the user (configs/p_view.yaml): the old walk-forward continued by two windows.

    python -m src.tchin.gl.view

Before anything is scored, window 16 is computed again on the longer data and must give the saved forecasts back.
Descriptive only: nothing is chosen here, and the period is no longer unseen afterwards.

# REQ: SPEC-§8.1-04 (opened by user decision, DEVIATIONS.md), SPEC-§1.2-02, SPEC-§8.1-07, SPEC-§8.1-12
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tchin.evaluation import portfolio as pf
from src.tchin.evaluation.backtest import load_prices
from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.gl import run3 as r3
from src.tchin.gl.data import load
from src.tchin.hr.band import market, run
from src.tchin.hr.trade_precision import measure
from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf
from src.tchin.train.walk_forward import Fold

CONFIG, OUT = Path("configs/p_view.yaml"), Path("experiments/p_view")
ART, CHECK = OUT / "artifacts", 16


def window_fold(dates: pd.DatetimeIndex, k: int, w: dict) -> Fold:
    """Window ``k`` of the walk-forward counted from the first test day, as in the saved windows 0-16."""
    c0, step, search = w["first_test"] + k * w["step"], w["step"], w["search"]
    return Fold(k, dates[: c0 - search], dates[c0 - search : c0], dates[c0 : c0 + step])


def linear(name: str, config: Path, ks: list[int], w: dict) -> pd.DataFrame:
    """Calibrated forecasts of windows ``ks``; the shrinkage uses the saved calibration rows of the earlier windows."""
    cfg = rr.load_config(config)
    old = Path("experiments/ra_tchin_g22" if name == "R0" else "experiments/ra_tchin_g13")
    file = ART / f"{name}.parquet"
    ctx = rr.context(cfg)
    if not file.exists():
        inp, tasks, parts = rr.make_inputs(ctx, cfg), rr.real_tasks(ctx), []
        for k in [CHECK, *ks]:
            fold, t = window_fold(ctx.dates, k, w), time.perf_counter()
            df = rr.run_linear(inp, tasks, fold, cfg)[0] if name == "R0" else rr.run_sparse(rr.VARIANTS[name.rsplit("_", 1)[0].replace("_", "-")], inp, tasks, fold, cfg)[0]
            parts.append(df)
            print(name, "window", k, round(time.perf_counter() - t), "s", flush=True)
        pd.concat(parts).to_parquet(file, index=False)
    new = pd.read_parquet(file)
    saved = rr.collect(old, "R0" if name == "R0" else "R1-sparse", list(range(CHECK + 1)))
    key = ["h", "segment", "pos"]
    a, b = (x[x["fold"] == CHECK].set_index(key)[["m", "linear", "chin"]].sort_index() for x in (new, saved))
    gap = float((a - b).abs().max().max())
    print(name, "largest difference from the saved window", CHECK, gap, flush=True)
    if not a.index.equals(b.index) or gap > 1e-6:
        raise SystemExit(f"{name} does not reproduce the saved window {CHECK}")
    raw = pd.concat([saved, new[new["fold"] > CHECK]], ignore_index=True)
    raw = raw.assign(y=raw.groupby("h", group_keys=False).apply(lambda g: pd.Series(ctx.frame[f"y_h{g.name}"].to_numpy(float)[g["pos"]], g.index)))
    out = rr.calibrate(raw, {k: w["first_test"] + k * w["step"] for k in range(max(ks) + 1)})
    return out[out["fold"] > CHECK]


def served(cfg: dict, name: str) -> pd.DataFrame:
    from src.tchin.ra.freeze import forecasts
    from src.tchin.ra.shortcuts import shortcuts
    from src.tchin.serving import registry

    ctx, model = rr.context(cfg), registry.load(name)
    x = shortcuts(ctx.frame, ctx.feature_columns)
    assert list(x.columns) == model["z"]
    return pd.DataFrame(forecasts(model, x.to_numpy(float), np.arange(len(x))).T, columns=[int(h) for h in model["horizons"]])


def gl_forecasts(u: r3.Setup, ks: list[int], device) -> dict:
    F = {}
    for k in [CHECK, *ks]:
        file = ART / f"gl_{k}.npz"
        if not file.exists():
            t = time.perf_counter()
            f, log = r3.window(u, k, device)
            r = np.flatnonzero(np.isfinite(f["G"][:, 0]))
            np.savez_compressed(file, rows=r, **{m: v[r] for m, v in f.items()})
            (ART / f"gl_{k}.json").write_text(json.dumps(log), encoding="utf-8")
            print("GL window", k, round(time.perf_counter() - t), "s", flush=True)
        q = np.load(file)
        if k == CHECK:
            old = np.load(f"experiments/gl_chin4/artifacts/own_{k:02d}.npz")
            # row numbers moved with the longer histories; only Samsung has a forecast of L, and its rows are in day order
            me, was = np.isfinite(q["L"][:, 0]), old["GSL"][np.isfinite(old["L"][:, 0])]
            gap = float(np.nanmax(np.abs(q["GSL"][me] - was)))
            print("GL largest difference from the saved window", k, gap, "largest forecast", float(np.nanmax(np.abs(was))), flush=True)
            if gap > 1e-3:
                raise SystemExit("GL-CHIN does not reproduce the saved window")
            continue
        for m in q.files:
            if m != "rows":
                F.setdefault(m, np.full(u.z.shape, np.nan))[q["rows"]] = q[m]
    return F


def score(y: np.ndarray, f: np.ndarray, base: np.ndarray, r0: np.ndarray, h: int) -> dict:
    share = lambda a: float(a.mean()) if len(a) else np.nan  # noqa: E731
    up, down, unit = f > 0, f < 0, ((y - base) ** 2).mean()
    e, block = ((y - r0) ** 2 - (y - f) ** 2) / unit, max(20, h)
    lo, hi = block_bootstrap_ci(e, block) if len(y) >= 3 * block and np.ptp(e) > 0 else (np.nan, np.nan)
    return {"n": len(y), "r2": 1 - ((y - f) ** 2).mean() / unit, "vs_r0": e.mean(), "vs_r0_lo": lo, "vs_r0_hi": hi,
            "rmse": float(np.sqrt(((y - f) ** 2).mean())), "mae": float(np.abs(y - f).mean()),
            "up_calls": int(up.sum()), "up_precision": share(y[up] > 0), "up_share": share(y > 0),
            "down_calls": int(down.sum()), "down_precision": share(y[down] < 0), "down_share": share(y < 0)}


def money(mu: dict, y1: np.ndarray, px: pd.DataFrame, cost: float) -> pd.DataFrame:
    """The fixed rule from cash on the first day of ``px``."""
    m, fill, out = market(px), px["open"].bfill().shift(-1).to_numpy(), []
    for name, f in mu.items():
        pos = pf.positions(f, 0.003)
        b, e = pf.events(pos)
        up, down = f > 0.003, f < -0.003
        out.append({"model": name, "final_krw": pf.START_CAPITAL * run(m, pos, cost)["equity"][-1], "buys": len(b), "sells": len(e), "held_share": pos.mean(),
                    "buy_signal_days": int(up.sum()), "buy_signal_precision": float((y1[up & np.isfinite(y1)] > 0).mean()) if up.any() else np.nan,
                    "sell_signal_days": int(down.sum()), "sell_signal_precision": float((y1[down & np.isfinite(y1)] < 0).mean()) if down.any() else np.nan,
                    **measure(pos, y1, fill, cost)})
    out.append({"model": "hold", "final_krw": pf.START_CAPITAL * run(m, np.ones(len(px)), cost)["equity"][-1]})
    return pd.DataFrame(out)


def main() -> int:
    from src.tchin.models.baselines.deep import resolve_device

    v = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    ART.mkdir(parents=True, exist_ok=True)
    rules = ART / "rules.sha256"  # the rules of the first run stay the rules
    if rules.exists() and rules.read_text() != mf.sha256_lf(CONFIG):
        raise SystemExit("configs/p_view.yaml changed after the first run")
    rules.write_text(mf.sha256_lf(CONFIG))
    c = yaml.safe_load(Path(v["models"]["gl_chin"]).read_text(encoding="utf-8"))
    base = yaml.safe_load(Path(v["models"]["gl_base"]).read_text(encoding="utf-8"))
    ks, w = v["walk_forward"]["windows"], base["window"]
    lin = {name: linear(name, Path(p), ks, w) for name, p in v["models"]["linear"].items()}
    fixed = served(rr.load_config(Path(v["models"]["linear"]["R0"])), "r0_v1")
    d, _ = load(base)
    u = r3.Setup(d, c, base)
    F = gl_forecasts(u, ks, resolve_device())

    s, first = d.store, w["first_test"] + ks[0] * w["step"]
    at = np.flatnonzero(u.samsung & (s.day >= first))
    day, dates, rows, series = s.day[at], d.dates[s.day[at]], [], []
    px = load_prices(Path("data/clean") / v["snapshot"], "2026-12-19").reindex(d.dates)
    cash, spans = [], {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in v["score"]["periods"].items()}
    for h in v["score"]["horizons"]:
        j = u.hs.index(h)
        by = {k: q[q["h"] == h].set_index("pos").reindex(day) for k, q in lin.items()}
        mu = {k: q["mu"].to_numpy(float) for k, q in by.items()} | {"R0_served": fixed[h].to_numpy()[day], "past_mean": u.mean[at, j]}
        mu |= {m: u.mean[at, j] + u.unit[at, j] * f[at, j] for m, f in F.items()}
        y, m0 = u.y[at, j], by["R0"]["m"].to_numpy(float)
        both = np.isfinite(y) & np.isfinite(by["R0"]["y"].to_numpy(float))
        np.testing.assert_allclose(y[both], by["R0"]["y"].to_numpy(float)[both], atol=1e-5)
        ok = np.isfinite(y) & np.all([np.isfinite(q) for q in mu.values()], axis=0)
        series.append(pd.DataFrame({"date": dates, "h": h, "y": y, "base": m0, **mu}))
        for name, (a, b) in spans.items():
            q = ok & (dates >= a) & (dates <= b)
            rows += [{"period": name, "h": h, "model": m, **score(y[q], f[q], m0[q], mu["R0"][q], h)} for m, f in mu.items()]
        if h == 1:
            for name, (a, b) in spans.items():
                p = px.loc[a:b]
                see = lambda x, i=p.index: pd.Series(x, dates).reindex(i).to_numpy(float)  # noqa: E731
                cash.append(money({m: see(f) for m, f in mu.items()}, see(y), p, v["money"]["cost_per_side"]).assign(period=name, days=len(p), first=p.index[0].date(), last=p.index[-1].date()))
    t, cash = pd.DataFrame(rows), pd.concat(cash)
    t.to_csv(OUT / "scores.csv", index=False)
    cash.to_csv(OUT / "money.csv", index=False)
    pd.concat(series).to_parquet(ART / "predictions.parquet", index=False)
    files = [CONFIG, *(Path(p) for p in (v["splits"], v["models"]["gl_chin"], v["models"]["gl_base"], *v["models"]["linear"].values()))]
    mf.write_json(OUT / "manifest.json", {"written_at": mf.utc_now(), "status": v["status"], "decision": "user, 2026-12-28", "config": v, "sha256": {p.as_posix(): mf.sha256_lf(p) for p in files},
                                          "data": {n: json.loads(Path(f"data/manifests/{n}.json").read_text("utf-8"))["sha256"] for n in (v["snapshot"], v["panel"])},
                                          "first": str(dates[0].date()), "last": str(dates[-1].date()), "members": r3_count(u), "environment": mf.environment(), **mf.git_info()})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    print(t.round(4).to_string(index=False), "\n", cash.round(3).to_string(index=False))
    return 0


def r3_count(u: r3.Setup) -> dict:
    s, years = u.d.store, u.d.dates.year.to_numpy()
    return {k: {int(y): int(len(np.unique(s.stock[q & (years[s.day] == y)]))) for y in (2025, 2026)} for k, q in {"global": u.members, "sector": u.sector}.items()}


if __name__ == "__main__":
    sys.exit(main())
