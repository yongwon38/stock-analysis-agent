"""GL-CHIN, second attempt: fixed time windows first, learned projections second (configs/gl_chin2.yaml).

    python -m src.tchin.gl.run2 --time        draw 99, last window: seconds only, no score is printed
    python -m src.tchin.gl.run2 --synthetic   planted signals, three gates; finished windows are kept
    python -m src.tchin.gl.run2               realized returns; refuses to start before the gates hold

Research evaluation, not an order path. The first attempt (gl/run.py, configs/gl_chin.yaml) stays as it was run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.tchin.gl import fixed as fx
from src.tchin.gl import run as g1
from src.tchin.gl.data import Data, load, relative_target, trailing
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/gl_chin2.yaml"), Path("experiments/gl_chin2")
MODELS = ("ridge", "lgbm", "main_only", "fixed", "chin")


def read_config() -> tuple[dict, dict]:
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return c, yaml.safe_load(Path(c["base"]).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ planted signals


def planted(d: Data, live_y: np.ndarray, signal: str, draw: int, syn: dict, first_test: int) -> tuple[np.ndarray, np.ndarray]:
    """As in the first attempt, but every mean and sd comes from the days before the first test day."""
    rng, (n, S), ok = np.random.default_rng([draw, 2027]), live_y.shape, np.isfinite(live_y)
    k, old = ok.sum(1, keepdims=True).clip(1), slice(first_test)

    def unit(a):
        a = np.where(ok, np.nan_to_num(a), np.nan)
        a = a - np.nansum(a, 1, keepdims=True) / k
        return a / np.sqrt(np.nanmean(a[old] ** 2))

    eps = np.sqrt(0.8) * rng.standard_normal((n + 20, S)) + np.sqrt(0.2 / 5) * rng.standard_normal((n + 20, 5)) @ rng.standard_normal((5, S))
    c = np.cumsum(eps, 0)
    noise = unit(c[20:] - c[:-20])
    if signal == "none":
        return noise, np.where(ok, 0.0, np.nan)
    z = lambda a: np.clip((a - np.nanmean(a[old])) / np.nanstd(a[old]), -3, 3)  # noqa: E731
    a, b = (7, 15) if signal == "pair_unlisted" else (5, 5)
    own = d.grid(np.arange(len(d.store.day)), trailing(d.store.own[["kr_005930_close__ret"]].to_numpy(float), d.store.start, [a])[:, 0])
    own = z(np.where(ok, own, np.nan))
    usd = z(trailing(d.day_x[["fx_usd_krw_close__ret"]].to_numpy(float), np.array([0, n]), [b]).astype(float))
    s = np.sqrt(syn["rho"]) * unit(own if signal == "main" else own * usd)
    return s + np.sqrt(1 - syn["rho"]) * noise, s


# ------------------------------------------------------------------ one window


def window(d: Data, w: fx.Windows, Y: np.ndarray, purge: int, k: int, c: dict, base: dict, device,
           only_forecast: np.ndarray | None = None) -> tuple[dict, list[dict]]:
    """{model: [store rows, L]} on the members of the test days, and one log per label. ``Y`` [store rows, L].
    ``only_forecast`` [store rows]: rows without a label that are forecast too."""
    s, n, use, s1 = d.store, len(d.dates), g1.members(d, base), c["stage1"]
    start = base["window"]["first_test"] + k * base["window"]["step"]
    end, first = min(start + base["window"]["step"], n), start - base["window"]["search"]
    m = {q: v[:, 0] for q, v in g1.label_masks(n, start, base["window"]["search"], [purge]).items()}
    lam, L = torch.tensor(s1["penalties"], device=device, dtype=torch.float64), Y.shape[1]
    t0 = time.perf_counter()

    def side(stop: int, last: int, part: str):
        g = fx.Design.build(w, d, use, stop, last, device, only_forecast)
        y = np.where(m[part][s.day[g.row]][:, None], Y[g.row], np.nan)
        sd = np.nanstd(y, 0)
        mo = fx.moments(g, y / sd, np.flatnonzero(m[part][:last]))
        return g, y / sd, sd, mo

    def solve(mo, lams, label, cols):
        sub = {"G": mo["G"][cols][:, cols], "b": mo["b"][cols][:, label]}
        _, group = torch.unique(gA.group[cols], return_inverse=True)
        B = torch.zeros((len(gA.group), len(label)), device=device, dtype=torch.float64)
        B[cols], gap = fx.group_lasso(sub["G"], sub["b"], lams, group, s1["iterations"], s1["tolerance"])
        return B, gap

    gA, yA, sdA, mA = side(first, start, "fit")
    v = np.where(m["search"][s.day[gA.row]][:, None], Y[gA.row], np.nan) / sdA
    mS = fx.moments(gA, v, np.arange(first, start))
    gB, yB, sdB, mB = side(start, end, "refit")
    test = np.arange(start, end)
    at_test, _ = gB.days(test)
    every = torch.arange(len(gA.group), device=device)
    label = torch.arange(L, device=device).repeat_interleave(len(lam))
    out = {q: np.full(Y.shape, np.nan) for q in ("main_only", "fixed", "chin")}
    logs, B_fit, B_all, chosen = [{} for _ in range(L)], None, None, None
    for name, cols in (("main_only", every[: gA.own.shape[1] * gA.own.shape[2]]), ("fixed", every)):
        B, gap = solve(mA, lam.repeat(L), label, cols)
        score = fx.loss(mS, B, label).reshape(L, len(lam))
        pick, null = score.argmin(1), mS["yy"] <= score.amin(1)
        A, gap2 = solve(mB, lam[pick], torch.arange(L, device=device), cols)
        A[:, null] = 0.0
        out[name][gB.row[at_test]] = fx.predict(gB, A, test) * sdB
        for q in range(L):
            logs[q][name] = {"penalty": None if null[q] else float(lam[pick[q]]), "gain": float(1 - score[q].min() / mS["yy"][q]), "gap": max(gap, gap2),
                             "blocks": int((torch.zeros(int(gA.group.max()) + 1, device=device, dtype=torch.float64).index_add(0, gA.group, A[:, q] ** 2) > 0).sum())}
        B_fit, B_all, chosen = B.reshape(len(B), L, len(lam))[:, torch.arange(L), pick], A, ~null
    t1 = time.perf_counter()
    out["chin"] = out["fixed"].copy()
    del mA, mS, mB
    if chosen.any():
        p, back = c["stage2"], base["inputs"]["lookback"]
        value = np.flatnonzero(d.layout.is_value[: s.own.shape[1]])
        steps, days = {}, (np.flatnonzero(m["fit"][:start]), np.arange(first, start), np.flatnonzero(m["refit"][:end]))
        for g, stop, y, B, phase in ((gA, first, yA, B_fit, 0), (gB, start, yB, B_all, 1)):
            todo = [q for q in range(L) if chosen[q] and (phase == 0 or steps.get(q, 0) > 0)]
            if not todo:
                continue
            z = fx.Paths.build(g, d, stop, back, p["q"], p["d_b"], device)
            number = np.full(s.own.shape[1], -1)
            number[value] = np.arange(len(value))
            number = torch.as_tensor(number, device=device)[z.feature]
            for q in todo:
                net = fx.Learned(g, z, B[:, q], number)
                if phase == 0:
                    both = np.where(np.isfinite(v[:, q]), v[:, q], y[:, q])
                    steps[q], curve = fx.learn(net, both, days[0], days[1], p, c["seed"])
                    logs[q]["chin"] = {"steps": steps[q], "gain": 1 - min(curve) / curve[0], "checks": len(curve)}
                else:
                    fx.learn(net, y[:, q], days[2], None, p, c["seed"], steps[q])
                    out["chin"][gB.row[at_test], q] = fx.forecast(net, test) * sdB[q]
            del z
            torch.cuda.empty_cache()
    for q in logs:
        q["seconds"] = [t1 - t0, time.perf_counter() - t1]
    return out, logs


def compare(d: Data, tab: g1.Table, y: np.ndarray, purge: int, k: int, base: dict) -> dict:
    """The ridge and LightGBM of the first attempt on the same members."""
    n, start, use = len(d.dates), base["window"]["first_test"] + k * base["window"]["step"], g1.members(d, base)
    masks = g1.label_masks(n, start, base["window"]["search"], [purge])
    new = np.flatnonzero(use & (d.store.day >= start) & (d.store.day < min(start + base["window"]["step"], n)))
    out = {q: np.full(len(y), np.nan) for q in ("ridge", "lgbm")}
    out["ridge"][new] = g1.ridge(tab, y[:, None], use, masks, new, base["models"]["ridge"])[0][:, 0]
    out["lgbm"][new] = g1.boosted(tab, y[:, None], use, masks, new, base["models"]["lgbm"], base["seed"])[:, 0]
    return out


# ------------------------------------------------------------------ synthetic


def stamp(c: dict, base: dict) -> dict:
    files = [Path("src/tchin/gl") / f for f in ("data.py", "run.py", "fixed.py", "run2.py", "real2.py")]
    return {"written_at": mf.utc_now(), "config": c, "base": base, "config_sha256": mf.sha256_lf(CONFIG), "base_sha256": mf.sha256_lf(Path(c["base"])),
            "code_sha256": {f.as_posix(): mf.sha256_lf(f) for f in files}, "environment": mf.environment(),
            "scope": "development windows only; the locked period P is not used", **mf.git_info()}


def judge(t: pd.DataFrame, gates: dict) -> tuple[pd.DataFrame, dict]:
    q = t.groupby(["model", "signal"])[["miss", "s2", "f2", "y2"]].sum()
    q["recovery"] = np.where(q["s2"] > 0, 1 - q["miss"] / q["s2"].where(q["s2"] > 0), np.nan)
    q["size"] = q["f2"] / q["y2"]
    v = {"pair": bool(q.loc[("chin", "pair"), "recovery"] >= gates["pair"]), "quiet": bool(q.loc[("chin", "none"), "size"] <= gates["quiet"]),
         "pair_unlisted": bool(q.loc[("chin", "pair_unlisted"), "recovery"] >= gates["pair_unlisted"])}
    return q, v | {"passes": all(v.values())}


def synthetic(d: Data, c: dict, base: dict, device) -> dict:
    syn, purge = c["synthetic"], base["targets"]["relative"]["purge"]
    live = relative_target(d, base["targets"]["relative"]["clip"], base["exclude"])
    cells = [(q, r) for q in syn["draws"] for r in syn["signals"]]
    made = [planted(d, live, r, q, syn, base["window"]["first_test"]) for q, r in cells]
    Y, w, tab, key = np.column_stack([d.rows(y) for y, _ in made]), fx.Windows(d, c), g1.Table(d, base), mf.sha256_lf(CONFIG)
    art = OUT / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    rows, logs = [], {}
    for k in syn["windows"]:
        f = art / f"synthetic_{k:02d}.json"
        if not f.exists() or json.loads(f.read_text(encoding="utf-8"))["config"] != key:
            t0 = time.perf_counter()
            F, log = window(d, w, Y, purge, k, c, base, device)
            part = []
            for j, (q, r) in enumerate(cells):
                P = {m: v[:, j] for m, v in F.items()} | compare(d, tab, Y[:, j], purge, k, base)
                y, s = made[j]
                for m in MODELS:
                    a = d.grid(np.arange(len(Y)), P[m])
                    ok = np.isfinite(a) & np.isfinite(y)
                    part.append({"draw": q, "signal": r, "window": k, "model": m, "n": int(ok.sum()), "miss": float(((s - a)[ok] ** 2).sum()),
                                 "s2": float((s[ok] ** 2).sum()), "f2": float((a[ok] ** 2).sum()), "y2": float((y[ok] ** 2).sum())})
            f.write_text(json.dumps({"config": key, "rows": part, "logs": {f"{q}/{r}": log[j] for j, (q, r) in enumerate(cells)},
                                     "seconds": time.perf_counter() - t0}), encoding="utf-8")
        got = json.loads(f.read_text(encoding="utf-8"))
        rows += got["rows"]
        logs[k] = got["logs"] | {"seconds": got["seconds"]}
        print("window", k, round(got["seconds"]), "s", flush=True)
    t = pd.DataFrame(rows)
    q, verdict = judge(t, c["gates"])
    t.to_csv(OUT / "synthetic_windows.csv", index=False)
    q.to_csv(OUT / "synthetic.csv")
    mf.write_json(OUT / "synthetic.json", {"verdict": verdict, "logs": logs, **stamp(c, base)})
    print(q[["recovery", "size"]].round(5).to_string(), "\n", verdict)
    return verdict


def allowed() -> bool:
    f = OUT / "synthetic.json"
    if not f.exists():
        return False
    j = json.loads(f.read_text(encoding="utf-8"))
    return bool(j["verdict"]["passes"]) and j["config_sha256"] == mf.sha256_lf(CONFIG)


def main(argv: list[str] | None = None) -> int:
    from src.tchin.models.baselines.deep import resolve_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    if not (a.time or a.synthetic) and not allowed():
        print("the synthetic gates do not hold for this configuration; the real run is not allowed")
        return 1
    (c, base), device = read_config(), resolve_device()
    d, _ = load(base)
    assert d.dates[-1] < pd.Timestamp("2024-12-19")  # REQ: SPEC-§8.1-04
    if a.time:
        live = relative_target(d, base["targets"]["relative"]["clip"], base["exclude"])
        Y = np.column_stack([d.rows(planted(d, live, r, 99, c["synthetic"], base["window"]["first_test"])[0]) for r in c["synthetic"]["signals"]])
        for k in (0, 16):
            _, log = window(d, fx.Windows(d, c), Y, base["targets"]["relative"]["purge"], k, c, base, device)
            print("window", k, "stage 1 and 2 seconds for 4 labels", [round(x, 1) for x in log[0]["seconds"]], "optimality gap", [f"{q['fixed']['gap']:.1e}" for q in log],
                  "blocks", [q["fixed"]["blocks"] for q in log], "checks", [q.get("chin", {}).get("checks") for q in log], flush=True)
        return 0
    if a.synthetic:
        synthetic(d, c, base, device)
        return 0
    from src.tchin.gl.real2 import real

    real(d, c, base, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
