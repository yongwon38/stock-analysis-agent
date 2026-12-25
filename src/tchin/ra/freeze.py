"""Freeze R0 on every day before the locked period, by the steps of its last test window moved to the end.

    python -m src.tchin.ra.freeze       # checks the steps on the last window, then writes models/<version>.json

The fit at day ``end`` chooses the penalty on [end-500, end-250), forecasts [end-250, end) for the shrinkage and
refits on everything before ``end``: what run.py does for the test window that starts at ``end``.

# REQ: SPEC-§8.1-04, SPEC-§4.1-06 (nothing from P is fitted or selected), RA-SPEC-§4.1, SPEC-§9-06
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.ra import linear as ln
from src.tchin.ra import run as rr
from src.tchin.ra.shortcuts import apply_scaler, fit_scaler, shortcuts
from src.tchin.ra.shrinkage import eta_for, fit_joint
from src.tchin.serving import registry

CONFIG, BLOCK = Path("configs/serving_r0.yaml"), 250


def fit_at(x: np.ndarray, tasks: list[rr.Task], end: int, cfg: dict, past: pd.DataFrame) -> dict:
    """``past``: the saved calibration rows of the earlier windows."""
    a, s0 = end - BLOCK - cfg["inner_validation_days"], end - BLOCK

    def fitted(stop: int):
        s = fit_scaler(x, slice(cfg["lookback"] - 1, stop))
        return rr.segment(tasks, stop, cfg), s, apply_scaler(x, s)

    seg, _, z = fitted(a)
    vr, vt = rr.validation(tasks, seg, s0)
    choice = [int(np.argmin([np.mean((vt[i, vr[i]] - z[vr[i]] @ ln.fit_linear(z[r], seg.target[i, r], g)) ** 2) for g in ln.GRID]))
              for i, r in enumerate(seg.rows)]
    beta = lambda seg, z, i: ln.fit_linear(z[seg.rows[i]], seg.target[i, seg.rows[i]], ln.GRID[choice[i]]) * seg.s[i]  # noqa: E731
    cal, _, zc = fitted(s0)
    last, scaler, zl = fitted(end)
    out = {}
    for i, t in enumerate(tasks):
        pos = np.arange(s0, end - t.h)
        p = past[(past["h"] == t.h) & (past["pos"] + t.h < end)]
        e = np.concatenate([p["y"] - p["m"], t.y[pos] - cal.level[i]])
        lin = np.concatenate([p["linear"], zc[pos] @ beta(cal, zc, i)])
        ok = np.isfinite(e)
        e, lin = e[ok], lin[ok]
        lam = fit_joint(e, lin, np.zeros_like(lin), eta_for(lin, t.h), 0.0)[0]
        out[str(t.h)] = {"hist_mean": float(last.level[i]), "beta": (lam * beta(last, zl, i)).tolist(), "lambda": lam,
                         "penalty": ln.GRID[choice[i]], "n_cal": len(e)}
    return {"scaler": {k: v.tolist() for k, v in scaler.items()}, "horizons": out}


def forecasts(model: dict, x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    z = apply_scaler(x[rows], {k: np.array(v) for k, v in model["scaler"].items()})
    return np.stack([m["hist_mean"] + z @ np.array(m["beta"]) for m in model["horizons"].values()])


def main() -> int:
    sc = registry.load_config(CONFIG)
    path = registry.MODELS / f"{sc['version']}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; a served model is never overwritten")
    cfg = rr.load_config(Path(sc["inputs_from"]))
    ctx = rr.context(cfg)
    tasks, folds = rr.real_tasks(ctx), len(ctx.folds)
    z = shortcuts(ctx.frame, ctx.feature_columns)
    x, n = z.to_numpy(float), len(ctx.frame)
    saved = rr.collect(Path(sc["results_from"]), "R0", list(range(folds)))
    cal = saved[(saved["segment"] == "cal")]
    starts = {k: rr.bounds(f, cfg)[2] for k, f in enumerate(ctx.folds)}
    old = rr.calibrate(saved, starts)

    k = folds - 1  # the same steps must give back the saved forecasts of the last window
    test = fit_at(x, tasks, starts[k], cfg, cal[cal["fold"] < k])
    rows = np.arange(starts[k], n)
    want = np.stack([old[(old["h"] == t.h) & (old["fold"] == k)].sort_values("pos")["mu"].to_numpy() for t in tasks])
    gap = float(np.abs(forecasts(test, x, rows) - want).max())
    print(f"largest difference from the saved forecasts of the last window: {gap:.2e}")
    if gap > 1e-6:
        raise SystemExit("the freezing steps do not reproduce the saved R0 forecasts")

    model = fit_at(x, tasks, n, cfg, cal)
    model = {"version": sc["version"], "name": "R0",
             "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
             "snapshot": cfg["snapshot"], "spread_from": sc["spread_from"],
             "spread_sha256": registry.load(sc["spread_from"])["sha256"], "first_day": str(pd.Timestamp(ctx.dates[0]).date()),
             "fitted_until": str(pd.Timestamp(ctx.dates[-1]).date()), "n": n, "z": list(z.columns),
             "parity_with_last_window": gap, **model}
    if model["fitted_until"] != sc["fitted_until"]:
        raise SystemExit(f"data end on {model['fitted_until']}")
    model["sha256"] = registry.digest(model)
    path.write_text(json.dumps(model, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({h: {q: v for q, v in m.items() if q != "beta"} for h, m in model["horizons"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
