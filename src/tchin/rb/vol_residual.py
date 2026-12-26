"""RA-TCHIN corrections learned on volatility-standardized residuals (configs/ra_vol_residual.yaml).

    python -m src.tchin.rb.vol_residual synthetic | real

Every model shares R0, the terms and the rows; only the use of the expected sd differs.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.tchin.evaluation import calibration as cal
from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.ra import evaluate as ev
from src.tchin.ra import linear as ln
from src.tchin.ra import run as rr
from src.tchin.ra import warmstart as ws
from src.tchin.rb import har as H
from src.tchin.rb import panel_volatility as V
from src.tchin.stdf.report import dist_row
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/ra_vol_residual.yaml"), Path("experiments/ra_vol_residual")
RAW = Path("data/raw/panel_v2/prices/005930.parquet")
MODELS, LINEAR, JOBS = ("R0", "R0-W", "B0", "B1", "B2"), ("R0", "R0-W"), 3
EXCLUDED = {"crisis": ("2008-10-01", "2009-10-31"), "covid": ("2019-11-22", "2020-11-25")}


# ------------------------------------------------------------------ expected sd, past only


def forward_har(hl: np.ndarray, y1: np.ndarray, h: int, c: dict) -> np.ndarray:
    """sd of the next h days for every day from ``first`` on; coefficients from labels that ended before the refit day."""
    n, x = len(hl), np.stack([np.log(V.roll(hl[None], w)[0] + V.FLOOR) for w in H.WINDOWS], 1)
    y, r2, out = V.ahead(y1 ** 2, h), pd.Series(np.r_[np.nan, y1[:-1] ** 2]), np.full(n, np.nan)
    month = r2.rolling(22, min_periods=11).mean().to_numpy()
    for p in range(c["first"], n, c["refit_every"]):
        t = np.arange(22, p - h)
        t = t[np.isfinite(y[t]) & np.isfinite(x[t]).all(1)]
        m, s = x[t].mean(0), x[t].std(0)
        z = lambda a, m=m, s=s: np.column_stack([np.ones(len(a)), (a - m) / s])  # noqa: E731
        b, _ = V.fit(z(x[t]), np.zeros(len(t)), y[t], c["penalty"])
        lo, hi = np.nanmin(month[:p]) * c["limits"][0], np.nanmax(month[:p]) * c["limits"][1]
        q = np.arange(p, min(p + c["refit_every"], n))
        out[q] = np.sqrt(h * np.clip(np.exp(z(x[q]) @ b), max(lo, V.FLOOR), hi))
    return pd.Series(out).ffill().to_numpy()


def forward_garch(y1: np.ndarray, hs: list[int], c: dict) -> dict[int, np.ndarray]:
    n, r = len(y1), np.r_[np.nan, y1[:-1]]
    days = np.flatnonzero(np.isfinite(r))
    out = {h: np.full(n, np.nan) for h in hs}
    for p in range(c["first"], n, c["refit_every"]):
        g = V.garch(r[days], days, p, min(p + c["refit_every"], n), hs, 0)
        new = g["days"] >= p
        for h in hs:
            out[h][g["days"][new]] = np.sqrt(h * np.maximum(g["GARCH-t"][h][new], V.FLOOR))
    return {h: pd.Series(x).ffill().to_numpy() for h, x in out.items()}


# ------------------------------------------------------------------ one window


class Kit:
    """Inputs of one process. The transforms of a stage do not depend on the target, so labels share them."""

    def __init__(self, inp: rr.Inputs, cfg: dict):
        self.inp, self.cfg, self.stages = inp, cfg, {}
        names = {g: i for i, g in enumerate(inp.layout.names)}
        self.pairs = np.array([[names[a], names[b]] for a, b in cfg["domain_pairs"]])
        self.grid = list(dict.fromkeys((t["r"], min(t["budget"], len(self.pairs))) for t in cfg["trials"]))

    def stage(self, end: int):
        if end not in self.stages:
            self.stages[end] = self.inp.stage(end)
        return self.stages[end]

    def z(self, end: int) -> np.ndarray:
        return self.stage(end).z.double().cpu().numpy()

    def design(self, end: int, g: tuple[int, int]) -> torch.Tensor:
        return ws.design(None, self.stage(end).u[g[0]], torch.as_tensor(self.pairs[: g[1]], device=self.inp.device))


def lasso(kit: Kit, end: int, g: tuple[int, int], rows: np.ndarray, y: np.ndarray, w: np.ndarray, h: int):
    """(coefficients, centers) in the units of ``kit.design(end, g)``. As ``warmstart.lasso_cv``, with a weight per row."""
    dev = kit.inp.device
    y, w = (torch.as_tensor(a, dtype=torch.float32, device=dev) for a in (y, w / w.mean()))

    def fitted(x: torch.Tensor, keep: torch.Tensor):
        x = x / x[keep].std(0).clamp(min=1e-6)
        v = w[keep] / w[keep].sum()
        x, t, s = x - v @ x[keep], y - v @ y[keep], w.sqrt()[:, None]
        top = (x[keep].T @ (w * t)[keep] / keep.sum()).abs().max()
        return x, t, ws._lasso(x * s, t * s[:, 0], keep, top * ladder)

    ladder = torch.logspace(0, -1.7, ws.ALPHAS, device=dev)
    err, used = torch.zeros_like(ladder), 0
    for part in np.array_split(np.arange(len(rows)), ws.BLOCKS)[1:]:
        cutoff = int(rows[part[0]])
        past = torch.as_tensor(rows + h < cutoff, device=dev)
        if int(past.sum()) < ws.MIN_FIT:
            continue
        x, t, b = fitted(kit.design(cutoff, g)[rows], past)
        at = torch.as_tensor(part, device=dev)
        err, used = err + (w[at, None] * (t[at, None] - x[at] @ b).square()).sum(0), used + 1
    if not used:
        raise ValueError("no block has enough earlier rows")
    x = kit.design(end, g)[rows]
    b = fitted(x, torch.ones(len(rows), dtype=torch.bool, device=dev))[2][:, err.argmin()]
    return b / x.std(0).clamp(min=1e-6), (w / w.sum()) @ x


def window(kit: Kit, task: rr.Task, fold, sd: np.ndarray, parts=("cal", "test"), names=MODELS) -> tuple[pd.DataFrame, dict]:
    cfg, h = kit.cfg, task.h
    a, s0, c0, e = rr.bounds(fold, cfg)

    def prepared(end: int):
        seg = rr.segment([task], end, cfg)
        r = seg.rows[0]
        own = r[np.isfinite(sd[r])]
        return seg, r, own, sd / np.median(sd[own])

    def line(end, g, weighted, seg, r, own, v):
        z = kit.z(end)
        if not weighted:
            return z @ ln.fit_linear(z[r], seg.target[0, r], g)
        k = 1 / v[own]
        k = k / np.sqrt(np.mean(k ** 2))
        return z @ ln.fit_linear(z[own] * k[:, None], seg.target[0, own] * k, g)

    def correct(end, g, name, resid, own, v, rows):
        q = own[np.isfinite(resid[own])]
        y, w = resid[q], np.ones(len(q))
        if name == "B1":
            w = v[q] ** -2
        elif name == "B2":
            y = y / v[q]
        b, m = lasso(kit, end, g, q, y, w, h)
        f = ((kit.design(end, g)[rows] - m) @ b).double().cpu().numpy()
        return f * np.minimum(v[rows], v[own].max()) if name == "B2" else f, int((b != 0).sum())

    first = prepared(a)
    seg, r, own, v = first
    vr, vt = rr.validation([task], seg, s0)
    vr, vt = vr[0], vt[0]
    loss = lambda f, w: float(np.average((vt[vr] - f) ** 2, weights=w))  # noqa: E731
    flat, inv = np.ones(len(vr)), v[vr] ** -2
    pick = {k: int(np.argmin([loss(line(a, g, k == "R0-W", *first)[vr], w) for g in ln.GRID])) for k, w in (("R0", flat), ("R0-W", inv))}
    base = ln.GRID[pick["R0"]]
    oof = lambda end, s: ln.crossfit_residual(kit.z(end), s.target[0], s.rows[0], h, base)  # noqa: E731
    resid, start = oof(a, seg), line(a, base, False, *first)[vr]
    for k in names:
        if k not in LINEAR:
            pick[k] = int(np.argmin([loss(start + correct(a, g, k, resid, own, v, vr)[0], flat if k == "B0" else inv) for g in kit.grid]))
    frames, terms = [], {}
    for end, stop, part in ((s0, c0, "cal"), (c0, e, "test")):
        if part not in parts:
            continue
        now = prepared(end)
        seg, r, own, v = now
        rows, resid = np.arange(end, stop), oof(end, seg)
        lin = {k: line(end, ln.GRID[pick[k]], k == "R0-W", *now)[rows] for k in LINEAR}
        for k in names:
            f = np.zeros(len(rows))
            if k not in LINEAR:
                f, terms[f"{part} {k}"] = correct(end, kit.grid[pick[k]], k, resid, own, v, rows)
            frames.append(rr.rows_frame([task], fold.fold_id, seg, part, rows, [lin.get(k, lin["R0"])], [f], [pick[k]], [0]).assign(model=k))
    return pd.concat(frames, ignore_index=True), {"choice": pick, "terms": terms}


# ------------------------------------------------------------------ planted signals


def planted(kit: Kit, y: np.ndarray, c: dict, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """label -> (target, true signal), in return units."""
    n, sd = len(y), np.nanstd(y)
    noise = y * np.random.default_rng(seed).choice([-1.0, 1.0], n)
    u = kit.stage(n).u[4].double().cpu().numpy()[:, :, 1]     # the 5-day window
    at = {g: i for i, g in enumerate(kit.inp.layout.names)}
    recent = pd.Series(np.r_[np.nan, y[:-1]]).rolling(60, min_periods=40).std().to_numpy()
    out = {"null||0": (noise, np.zeros(n))}
    for a, b in c["signals"]:
        for size in c["size"]:
            s = u[:, at[a]] * u[:, at[b]]
            s = s - s[kit.inp.lookback - 1:].mean()
            if size == "proportional":
                s = s * recent
            use = s[kit.inp.lookback - 1:]
            s = (s - np.nanmean(use)) / np.nanstd(use)
            for rho in c["strength"]:
                true = np.sqrt(rho) * sd * s
                out[f"{a}*{b}|{size}|{rho:g}"] = (true + np.sqrt(1 - rho) * noise, true)
    return out


_STATE: dict = {}


def state() -> dict:
    if not _STATE:
        c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        cfg = rr.load_config(Path(c["inputs"]))
        ctx = rr.context(cfg)
        y1 = ctx.frame["y_h1"].to_numpy(float)
        hl = V.high_low(pd.read_parquet(RAW), pd.DatetimeIndex(ctx.dates))
        hs = c["real"]["horizons"]
        _STATE.update(c=c, cfg=cfg, ctx=ctx, y1=y1, kit=Kit(rr.make_inputs(ctx, cfg), cfg), sd={h: forward_har(hl, y1, h, c["sd"]) for h in hs})
    return _STATE


def synthetic_job(args: tuple[int, list[int]]) -> pd.DataFrame:
    k, seeds = args
    st, rows = state(), []
    for seed in seeds:
        for key, (y, true) in planted(st["kit"], st["y1"], st["c"]["synthetic"], seed).items():
            q, _ = window(st["kit"], rr.Task(key, 1, y), st["ctx"].folds[k], st["sd"][1], ("test",), ("B0", "B1", "B2"))
            for m, g in q.groupby("model"):
                s, f = true[g["pos"]], g["chin"].to_numpy()
                rows.append({"label": key, "seed": seed, "window": k, "model": m, "n": len(g), "miss": ((s - f) ** 2).sum(), "signal": (s ** 2).sum(), "f2": (f ** 2).sum(), "var_y": np.nanvar(y)})
        print(f"window {k} seed {seed}", flush=True)
    return pd.DataFrame(rows)


def judge_synthetic(t: pd.DataFrame, g: dict) -> tuple[pd.DataFrame, dict]:
    q = t.groupby(["label", "seed", "model"], as_index=False).agg(miss=("miss", "sum"), signal=("signal", "sum"), f2=("f2", "sum"), n=("n", "sum"), var_y=("var_y", "mean"))
    q[["pair", "size", "strength"]] = q["label"].str.split("|", expand=True)
    q["strength"] = q["strength"].astype(float)
    quiet = (q["f2"] / q["n"] / q["var_y"])[q["strength"] == 0].groupby(q["model"]).mean()
    q = q[q["strength"] > 0].assign(recovery=lambda x: 1 - x["miss"] / x["signal"])
    weak = q[q["strength"] == g["finds"]["strength"]]
    seeds, cells = weak.pivot_table(index="seed", columns="model", values="recovery"), q.pivot_table(index=["size", "strength"], columns="model", values="recovery")
    got = {}
    for m in ("B1", "B2"):
        d, k = seeds[m] - seeds["B0"], cells[m] - cells["B0"]
        a = {"recovery": float(seeds[m].mean()), "recovery_B0": float(seeds["B0"].mean()), "over_B0": float(d.mean()), "seeds_positive": int((d > 0).sum()), "quiet": float(quiet[m]), "quiet_B0": float(quiet["B0"]),
             "worst_cell_over_B0": float(k.min())}
        a["finds"] = a["over_B0"] >= g["finds"]["over_B0_at_least"] and a["seeds_positive"] >= g["finds"]["seeds_positive"]
        a["is_quiet"] = a["quiet"] <= g["quiet"]["variance_of_correction_at_most"]
        a["harmless"] = a["worst_cell_over_B0"] >= g["harmless"]["over_B0_at_least"]
        got[m] = a | {"passed": bool(a["finds"] and a["is_quiet"] and a["harmless"])}
    good = [m for m in got if got[m]["passed"]]
    return q, got | {"candidate": max(good, key=lambda m: got[m]["recovery"]) if good else None}


# ------------------------------------------------------------------ real returns


def real_job(args: tuple[int, str | None]) -> tuple[pd.DataFrame, list]:
    k, garch_for = args
    st, frames, logs = state(), [], []
    for h in st["c"]["real"]["horizons"]:
        task = rr.Task(f"h{h}", h, st["ctx"].frame[f"y_h{h}"].to_numpy(float))
        q, log = window(st["kit"], task, st["ctx"].folds[k], st["sd"][h])
        frames.append(q)
        logs.append({"window": k, "h": h, **log})
        if garch_for:
            if "garch" not in st:
                st["garch"] = forward_garch(st["y1"], st["c"]["real"]["horizons"], st["c"]["sd"])
            q, log = window(st["kit"], task, st["ctx"].folds[k], st["garch"][h], names=(garch_for,))
            frames.append(q.assign(model=f"{garch_for} GARCH-t"))
    print(f"window {k}", flush=True)
    return pd.concat(frames), logs


def verdict(r2: pd.Series, nll: pd.Series, lower: dict, better: int, m: str, g: dict) -> str:
    others = g["r2_above"]
    if not all(r2[m] > r2[o] and nll[m] < nll[o] for o in others):
        return "stop"
    sure = all(lower[o] > 0 for o in g["nll_ci95_above_zero_against"]) and better >= g["better_windows_than_R0"]
    return "confirmed" if sure else "promising"


def assess(long: pd.DataFrame, width: pd.DataFrame, m: str, c: dict) -> tuple[pd.DataFrame, dict]:
    """long: model, h, fold, date, y, m, mu. width: h, date, HAR, nu_har."""
    q = long.merge(width, on=["h", "date"], how="left", validate="m:1")
    if q["HAR"].isna().any():
        raise ValueError("a day has no width")
    q["nll"] = H.point_nll(q["y"].to_numpy(), cal.Dist("t", q["mu"].to_numpy(), H.spread(q["HAR"].to_numpy(), q["nu_har"].to_numpy(), q["h"].to_numpy()), q["nu_har"].to_numpy()))
    q["e2"], q["b2"] = (q["y"] - q["mu"]) ** 2, (q["y"] - q["m"]) ** 2
    rows = []
    for (name, h), g in q.groupby(["model", "h"], sort=False):
        d = cal.Dist("t", g["mu"].to_numpy(), H.spread(g["HAR"].to_numpy(), g["nu_har"].to_numpy(), h), g["nu_har"].to_numpy())
        rows.append({"model": name, "h": h, **{k: v for k, v in dist_row(g["y"].to_numpy(), d).items() if k in ("nll", "crps", "cover_0.8")}})
    one = q[q["h"] == c["decision_horizon"]].sort_values("date")
    by = {k: g.set_index("date") for k, g in one.groupby("model")}
    gain = {o: (by[o]["nll"] - by[m]["nll"]) for o in c["confirmed"]["r2_above"]}
    ci = {o: block_bootstrap_ci(x.to_numpy(), c["block_days"]) for o, x in gain.items()}
    mse = {o: block_bootstrap_ci((by[o]["e2"] - by[m]["e2"]).to_numpy() / by[m]["b2"].mean(), c["block_days"]) for o in gain}
    s = one.groupby("model")[["e2", "b2"]].sum()
    r2, nll = 1 - s["e2"] / s["b2"], one.groupby("model")["nll"].mean()
    f = one.groupby(["model", "fold"])["e2"].sum()
    better = int((f[m] < f["R0"]).sum())
    out = {"candidate": m, "r2": r2.to_dict(), "nll": nll.to_dict(), "nll_gain": {o: {"mean": float(x.mean()), "ci95": ci[o]} for o, x in gain.items()}, "r2_gain_ci95": mse, "better_windows_than_R0": better,
           "verdict": verdict(r2, nll, {o: ci[o][0] for o in ci}, better, m, c["confirmed"])}
    keep = ~np.logical_or.reduce([one["date"].between(*p) for p in EXCLUDED.values()])
    s = one[keep].groupby("model")[["e2", "b2", "nll"]].agg({"e2": "sum", "b2": "sum", "nll": "mean"})
    return pd.DataFrame(rows), out | {"without_crisis_and_covid": {"r2": (1 - s["e2"] / s["b2"]).to_dict(), "nll": s["nll"].to_dict()}}


def save(name: str, body: dict, c: dict, t0: float) -> None:
    mf.write_json(OUT / f"{name}.json", {"written_at": mf.utc_now(), "config": c, "config_sha256": mf.sha256_lf(CONFIG), "code_sha256": mf.sha256_lf(Path(__file__)), "seconds": time.time() - t0, **body,
                                         "scope": "development days only; the locked period P is not used", "environment": mf.environment(), **mf.git_info()})


def main(argv: list[str] | None = None) -> int:
    what, t0 = (argv or sys.argv[1:])[0], time.time()
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
    if what == "synthetic":
        with ProcessPoolExecutor(JOBS) as pool:
            t = pd.concat(pool.map(synthetic_job, [(k, c["synthetic"]["seeds"]) for k in c["synthetic"]["windows"]]))
        t.to_csv(OUT / "synthetic_raw.csv", index=False)
        q, got = judge_synthetic(t, c["synthetic"]["gates"])
        q.to_csv(OUT / "synthetic.csv", index=False)
        save("synthetic", {"decision": got}, c, t0)
        print(json.dumps(got, indent=1))
        print(q.pivot_table(index=["pair", "size", "strength"], columns="model", values="recovery").round(3).to_string())
        return 0
    m = json.loads((OUT / "synthetic.json").read_text(encoding="utf-8"))["decision"]["candidate"]
    if m is None:
        raise SystemExit("no candidate passed the synthetic gates: stop")
    st = state()
    with ProcessPoolExecutor(JOBS) as pool:
        got = list(pool.map(real_job, [(k, m) for k in range(c["real"]["windows"])]))
    raw = pd.concat([g[0] for g in got], ignore_index=True)
    starts = {f.fold_id: rr.bounds(f, st["cfg"])[2] for f in st["ctx"].folds}
    long = pd.concat([rr.calibrate(g, starts).assign(model=k) for k, g in raw.groupby("model", sort=False)], ignore_index=True)
    long = long[long["y"].notna()].assign(date=lambda x: pd.DatetimeIndex(st["ctx"].dates)[x["pos"]])
    long.to_parquet(OUT / "artifacts" / "forecasts.parquet")
    width = pd.read_parquet(H.OUT / "artifacts" / "forecasts.parquet").rename(columns={"origin": "date"})[["h", "date", "HAR", "nu_har"]]
    dist, body = assess(long, width, m, c["real"])
    table = pd.DataFrame([{"model": k, "h": h, **ev.describe(g.sort_values("pos"), h)} for (k, h), g in long.groupby(["model", "h"], sort=False)])
    cash = ev.money(long, st["ctx"], st["cfg"].get("price_snapshot", st["cfg"]["snapshot"]))
    table = table.merge(cash, on=["model", "h"], how="left").merge(dist, on=["model", "h"])
    table.to_csv(OUT / "metrics.csv", index=False)
    hold = cash[cash["model"] == "buy_and_hold"].iloc[0]
    save("real", {"decision": body, "hold": [float(hold["final_krw"]), float(hold["final_krw_cost15bp"])], "windows": [x for g in got for x in g[1]]}, c, t0)
    print(json.dumps(body, indent=1, default=float))
    print(table[["model", "h", "n", "r2", "r2_raw", "better_folds", "up_precision", "up_share", "down_precision", "down_share", "equals_mean", "nll", "crps", "cover_0.8", "final_krw", "final_krw_cost15bp"]].round(4).to_string())
    print("hold", hold.to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
