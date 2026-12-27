"""GL-CHIN on the own future return of Samsung (configs/gl_chin3.yaml).

    python -m src.tchin.gl.run3 --time        random labels, windows 0 and 16: seconds only
    python -m src.tchin.gl.run3 --synthetic   small planted test of the final structure
    python -m src.tchin.gl.run3               realized returns; refuses to start before the planted test holds

--rules gl_chin4: the second run, with penalties fitted to the noise of each block (configs/gl_chin4.yaml).

Research evaluation, not an order path. Finished windows are kept and skipped on a restart.
"""
# REQ: SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-04, SPEC-§8.1-09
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

from src.tchin.gl import own as ow
from src.tchin.gl import run as g1
from src.tchin.gl.data import RET, Data, choose_peers, load, trailing
from src.tchin.gl.fixed import Windows
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/gl_chin3.yaml"), Path("experiments/gl_chin3")
STEPS = ("L", "G", "GS", "GL", "GSL", "GS_check", "GSL_check")
WINDOWS = {"windows": [1, 3, 5, 10, 20, 60], "representative": {"own": RET, "own_volume": "kr_005930_volume__dvol", "peers": "peers__ret"}}


def read_config() -> tuple[dict, dict]:
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return c, yaml.safe_load(Path(c["base"]).read_text(encoding="utf-8"))


class Setup:
    """Everything that does not depend on the window."""

    def __init__(self, d: Data, c: dict, base: dict):
        s, t = d.store, c["target"]
        have, hs = list(base["targets"]["own"]["horizons"]), list(t["horizons"])
        self.d, self.c, self.base, self.hs = d, c, base, hs
        self.y = np.column_stack([s.y[:, have.index(h)] if h in have else ow.chained(s.y, s.start, have, (20, 5, 5)) for h in hs]).astype(float)
        self.mean = ow.past_mean(self.y, s.start, hs)
        self.unit = d.sd[:, None] * np.sqrt(np.asarray(hs, float))
        self.z = np.clip((self.y - self.mean) / self.unit, -5, 5)
        self.full = np.arange(len(s.day)) - s.start[s.stock] >= base["inputs"]["lookback"] - 1
        self.members, self.samsung = g1.members(d, base), self.full & (s.stock == s.target)
        self.sector, self.check = self.sectors()
        self.w, self.tab = Windows(d, WINDOWS), g1.Table(d, base)

    def sectors(self) -> tuple[np.ndarray, np.ndarray]:
        s, d = self.d.store, self.d
        code = pd.read_parquet(Path(self.base["raw"]) / "candidates.parquet").set_index("symbol")["industry"].reindex(s.symbols)
        chips = code.isin(self.c["adapters"]["sector"]["codes"]).to_numpy()
        ret = np.full((len(d.dates), len(s.symbols)), np.nan)
        ret[s.day, s.stock] = s.own[RET].to_numpy(float)
        ranked = np.zeros(ret.shape, bool)
        ranked[s.day, s.stock] = np.isfinite(s.rank)
        years, p = d.dates.year.to_numpy(), self.base["inputs"]["peers"]
        pools = {y: ranked[years == y].any(0) for y in np.unique(years) if ranked[years == y].any()}
        near = {y: w[s.target] > 0 for y, w in choose_peers(ret, years, pools, p["count"], p["days"], p["min_days"]).items()}
        table = np.zeros(ret.shape, bool)
        for y, q in near.items():
            table[years == y] = q
        table[:, s.target] = False
        return self.members & chips[s.stock], self.full & table[s.day, s.stock]


def lasso(g: ow.Own, z: np.ndarray, use: np.ndarray, day: np.ndarray, masks: dict, last: int, fr, pick: np.ndarray | None, first: torch.Tensor | None = None, lag: int | None = None):
    """One fit per column of ``z`` [rows of g, L]. Without ``pick`` the best fraction is chosen on the search days.
    Returns (B [A, L], a [L], picks, zero is better [L], logs)."""
    part = "fit" if pick is None else "refit"
    seen = lambda k: np.where((use & masks[k][day])[:, None], z, np.nan)  # noqa: E731
    mo = ow.moments(g, seen(part), np.flatnonzero(masks[part][:last]), lag)
    Bs, picks, zero, logs = [], [], [], []
    for q in range(z.shape[1]):
        B, log = ow.path(mo["G"], mo["b"][:, q], g.group, fr if pick is None else [fr[pick[q]]], None if first is None else first[:, q],
                         None if lag is None else ow.block_weights(mo["noise"][:, q], g.group))
        a, best, null = mo["y"][q] - mo["x"] @ B, 0, False
        if pick is None:
            v = seen("search")[:, q]
            at, f = ow.outputs(g, B, a, np.flatnonzero(masks["search"][:last]), np.isfinite(v))
            w = g1.day_weight(day[at], last)
            loss = np.average((v[at][:, None] - f) ** 2, axis=0, weights=w)
            best, null = int(loss.argmin()), bool(loss.min() >= np.average(v[at] ** 2, weights=w))
            log = {"gain": float(1 - loss.min() / np.average(v[at] ** 2, weights=w)), "fraction": fr[best], "zero": null, "path": log}
        Bs.append(B[:, best]), picks.append(best), zero.append(null), logs.append(log)
    B = torch.stack(Bs, 1)
    a = mo["y"] - mo["x"] @ B
    del mo
    return B, a, np.array(picks), np.array(zero), logs


def chin(u: Setup, z: np.ndarray, use: np.ndarray, extra: np.ndarray, purge: int, k: int, designs: dict, device) -> dict:
    """Penalty on the search year, then refit on everything that ended before the window. ``designs`` keeps the two designs of a window."""
    n, w = len(u.d.dates), u.base["window"]
    start = w["first_test"] + k * w["step"]
    end, first = min(start + w["step"], n), start - w["search"]
    masks = {a: b[:, 0] for a, b in g1.label_masks(n, start, w["search"], [purge]).items()}
    if not designs:
        designs["a"] = ow.Own.build(u.w, u.d, use, use, first, start, device)
        designs["b"] = ow.Own.build(u.w, u.d, use | extra, use, start, end, device)
    gA, gB, day, fr = designs["a"], designs["b"], u.d.store.day, u.c["global"]["penalties_over_smallest_zero_penalty"]
    lag = 2 * purge if u.c["global"].get("block_weight") == "noise" else None
    first_B, _, pick, zero, la = lasso(gA, z[gA.row], use[gA.row], day[gA.row], masks, start, fr, None, None, lag)
    B, a, _, _, lb = lasso(gB, z[gB.row], use[gB.row], day[gB.row], masks, end, fr, pick, first_B, lag)
    return {"g": gB, "B": B, "a": a, "zero": zero, "refit": masks["refit"], "start": start, "end": end, "log": [{**x, "refit": y} for x, y in zip(la, lb, strict=True)]}


def adapted(u: Setup, m: dict, h: int, z: np.ndarray) -> tuple[dict, dict]:
    """Samsung's forecasts of Global and of its corrections, [rows of g] each."""
    g, day, stock = m["g"], u.d.store.day[m["g"].row], u.d.store.stock[m["g"].row]
    use, dims = u.members[g.row], u.c["adapters"]["dimensions"][h]
    parts = ow.block_outputs(g, m["B"][:, 0], np.arange(m["end"]))
    old = use & (day < m["start"])
    phi = ow.components(parts, old, np.where(old, g1.day_weight(day, m["end"]), 0.0), dims)
    base = np.zeros(len(day)) if m["zero"][0] else parts.sum(1) + float(m["a"][0])
    zz = np.where(m["refit"][day], z[g.row], np.nan)

    def fit(rows, now):
        at = np.flatnonzero(rows & np.isfinite(zz))
        b, log = ow.adapter(phi[at], zz[at] - now[at], g1.day_weight(day[at], m["end"]) / h)
        return now + phi @ b, log

    me = stock == u.d.store.target
    f, log = {"G": base}, {"dimensions": phi.shape[1]}
    f["GL"], log["GL"] = fit(me, base)
    for name, rows in (("", u.sector), ("_check", u.check)):
        f["GS" + name], log["GS" + name] = fit(rows[g.row], base)
        f["GSL" + name], log["GSL" + name] = fit(me, f["GS" + name])
    return f, log


def window(u: Setup, k: int, device) -> tuple[dict, dict]:
    """{model: [N, H]} in units of z on the test days (Samsung for every model, members too for G, ridge and lgbm)."""
    s, H = u.d.store, len(u.hs)
    out, logs, dg, dl = {m: np.full((len(s.day), H), np.nan) for m in (*STEPS, "ridge", "lgbm")}, {}, {}, {}
    everyone = u.samsung | u.sector | u.check
    for j, h in enumerate(u.hs):
        t0 = time.perf_counter()
        z = u.z[:, j]
        m = chin(u, z[:, None], u.members, everyone, h, k, dg, device)
        f, log = adapted(u, m, h, z)
        g, now = m["g"], s.day[m["g"].row] >= m["start"]
        me = now & u.samsung[g.row]
        for q, v in f.items():
            at = now if q == "G" else me
            out[q][g.row[at], j] = v[at]
        zero, glog, start, end = bool(m["zero"][0]), m["log"][0], m["start"], m["end"]
        del m
        t1 = time.perf_counter()
        a = chin(u, z[:, None], u.samsung, u.samsung, h, k, dl, device)
        at, v = ow.outputs(a["g"], a["B"], a["a"], np.arange(start, end))
        out["L"][a["g"].row[at], j] = 0.0 if a["zero"][0] else v[:, 0]
        logs[h] = {"G": glog, "G_zero": zero, "adapters": log, "L": a["log"][0], "L_zero": bool(a["zero"][0]), "seconds": [t1 - t0, time.perf_counter() - t1]}
        del a
        torch.cuda.empty_cache()
    t0 = time.perf_counter()
    masks = g1.label_masks(len(u.d.dates), start, u.base["window"]["search"], u.hs)
    new = np.flatnonzero((u.members | u.samsung) & (s.day >= start) & (s.day < end))
    out["ridge"][new], logs["ridge"] = g1.ridge(u.tab, u.z, u.members, masks, new, u.base["models"]["ridge"])
    out["lgbm"][new] = g1.boosted(u.tab, u.z, u.members, masks, new, u.base["models"]["lgbm"], u.c["seed"])
    logs["tabular_seconds"] = time.perf_counter() - t0
    return out, logs


# ------------------------------------------------------------------ planted signals


def planted(u: Setup, signal: str, draw: int) -> tuple[np.ndarray, np.ndarray]:
    """([N] label, [N] planted part) of the 99 stocks; means and sds from the days before the first test day."""
    y, s, d = u.c["synthetic"], u.d.store, u.d
    h, n, S = y["horizon"], len(d.dates), len(s.symbols)
    ok = u.members & np.isfinite(u.z[:, u.hs.index(h)])
    old = ok & (s.day < u.base["window"]["first_test"])
    rng, share = np.random.default_rng([draw, 2028]), y["common_noise"]
    e = np.cumsum(np.sqrt(1 - share) * rng.standard_normal((n + h, S)) + np.sqrt(share) * rng.standard_normal((n + h, 1)), 0)
    noise = ((e[h:] - e[:-h]) / np.sqrt(h))[s.day, s.stock]
    noise = noise / noise[old].std()
    if signal == "none":
        return np.where(ok, noise, np.nan), np.where(ok, 0.0, np.nan)
    unit = lambda a: np.clip((a - np.nanmean(a[old])) / np.nanstd(a[old]), -3, 3)  # noqa: E731
    v = np.nan_to_num(unit(trailing(s.own[[RET]].to_numpy(float), s.start, [5])[:, 0]))
    if signal == "pair":
        v = v * np.nan_to_num(unit(trailing(d.day_x[["fx_usd_krw_close__ret"]].to_numpy(float), np.array([0, n]), [5])[:, 0][s.day]))
    v = np.sqrt(y["rho"]) * (v - v[old].mean()) / v[old].std()
    return np.where(ok, v + np.sqrt(1 - y["rho"]) * noise, np.nan), np.where(ok, v, np.nan)


def synthetic(u: Setup, device) -> dict:
    y = u.c["synthetic"]
    cells = [(q, r) for q in y["draws"] for r in y["signals"]]
    made = [planted(u, r, q) for q, r in cells]
    Z, rows, logs = np.column_stack([a for a, _ in made]), [], {}
    for k in y["windows"]:
        t = time.perf_counter()
        m = chin(u, Z, u.members, u.members, y["horizon"], k, {}, device)
        at, f = ow.outputs(m["g"], m["B"], m["a"], np.arange(m["start"], m["end"]))
        r = m["g"].row[at]
        for q, (draw, signal) in enumerate(cells):
            v, s = Z[r, q], made[q][1][r]
            ok, p = np.isfinite(v), np.zeros(len(r)) if m["zero"][q] else f[:, q]
            rows.append({"draw": draw, "signal": signal, "window": k, "n": int(ok.sum()), "miss": ((s - p)[ok] ** 2).sum(), "s2": (s[ok] ** 2).sum(),
                         "f2": (p[ok] ** 2).sum(), "y2": (v[ok] ** 2).sum()})
        logs[k] = {"fits": m["log"], "seconds": time.perf_counter() - t}
        print("window", k, round(logs[k]["seconds"]), "s", flush=True)
        del m
        torch.cuda.empty_cache()
    t = pd.DataFrame(rows)
    q = t.groupby("signal")[["miss", "s2", "f2", "y2"]].sum()
    q["recovery"], q["size"] = np.where(q["s2"] > 0, 1 - q["miss"] / q["s2"].where(q["s2"] > 0), np.nan), q["f2"] / q["y2"]
    g = y["gates"]
    v = {"main": bool(q.loc["main", "recovery"] >= g["main"]), "pair": bool(q.loc["pair", "recovery"] >= g["pair"]), "quiet": bool(q.loc["none", "size"] <= g["quiet"])}
    v["passes"] = all(v.values())
    t.to_csv(OUT / "synthetic_windows.csv", index=False)
    q.to_csv(OUT / "synthetic.csv")
    mf.write_json(OUT / "synthetic.json", {"verdict": v, "logs": logs, **stamp(u.c, u.base)})
    print(q[["recovery", "size"]].round(5).to_string(), "\n", v)
    return v


# ------------------------------------------------------------------ run


def stamp(c: dict, base: dict) -> dict:
    files = [Path("src/tchin/gl") / f for f in ("data.py", "run.py", "fixed.py", "own.py", "run3.py", "real3.py")]
    return {"written_at": mf.utc_now(), "config": c, "base": base, "config_sha256": mf.sha256_lf(CONFIG), "base_sha256": mf.sha256_lf(Path(c["base"])),
            "code_sha256": {f.as_posix(): mf.sha256_lf(f) for f in files}, "environment": mf.environment(),
            "scope": "development windows only; the locked period P is not used", **mf.git_info()}


def allowed(exception: str | None = None) -> bool:
    """The planted test was run with this configuration and passed, or the user decided to go on although it failed."""
    f = OUT / "synthetic.json"
    if not f.exists():
        return False
    j = json.loads(f.read_text(encoding="utf-8"))
    return (bool(j["verdict"]["passes"]) or bool(exception)) and j["config_sha256"] == mf.sha256_lf(CONFIG)


def forecasts(u: Setup, device) -> tuple[dict, dict]:
    art, n = OUT / "artifacts", len(u.d.dates)
    art.mkdir(parents=True, exist_ok=True)
    F, logs = {m: np.full(u.z.shape, np.nan) for m in (*STEPS, "ridge", "lgbm")}, {}
    for k in range(len(range(u.base["window"]["first_test"], n, u.base["window"]["step"]))):
        npz, js = art / f"own_{k:02d}.npz", art / f"own_{k:02d}.json"
        if not js.exists():
            t = time.perf_counter()
            f, log = window(u, k, device)
            r = np.flatnonzero(np.isfinite(f["G"][:, 0]))
            np.savez_compressed(npz, rows=r, **{m: v[r] for m, v in f.items()})
            js.write_text(json.dumps({"config": mf.sha256_lf(CONFIG), "logs": log, "seconds": time.perf_counter() - t}), encoding="utf-8")
        j, q = json.loads(js.read_text(encoding="utf-8")), np.load(npz)
        if j["config"] != mf.sha256_lf(CONFIG):
            raise SystemExit(f"{js} belongs to another configuration")
        for m in F:
            F[m][q["rows"]] = q[m]
        logs[k] = j
        print("window", k, round(j["seconds"]), "s", flush=True)
    return F, logs


def main(argv: list[str] | None = None) -> int:
    from src.tchin.models.baselines.deep import resolve_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--rules", default="gl_chin3", choices=("gl_chin3", "gl_chin4"))
    ap.add_argument("--user-exception", help="the user's decision to run although the planted test failed; kept with the results, which are then exploratory")
    a = ap.parse_args(argv)
    global CONFIG, OUT
    CONFIG, OUT = Path(f"configs/{a.rules}.yaml"), Path(f"experiments/{a.rules}")
    if not (a.time or a.synthetic) and not allowed(a.user_exception):
        print("the planted test does not hold for this configuration; the real run is not allowed")
        return 1
    (c, base), device = read_config(), resolve_device()
    d, _ = load(base)
    assert d.dates[-1] < pd.Timestamp(c["locked_from"])  # REQ: SPEC-§8.1-04
    u = Setup(d, c, base)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.time:
        rng, n = np.random.default_rng(99), len(d.dates)
        for j, h in enumerate(u.hs):  # random labels with the real pattern of missing values
            e = np.cumsum(0.85 * rng.standard_normal((n + h, len(d.store.symbols))) + 0.5 * rng.standard_normal((n + h, 1)), 0)
            u.z[:, j] = np.where(np.isfinite(u.z[:, j]), ((e[h:] - e[:-h]) / np.sqrt(h))[d.store.day, d.store.stock], np.nan)
        for k in (0, 16):
            t = time.perf_counter()
            _, log = window(u, k, device)
            print("window", k, round(time.perf_counter() - t), "s", {h: [round(x, 1) for x in log[h]["seconds"]] for h in u.hs}, "tabular", round(log["tabular_seconds"], 1), flush=True)
        return 0
    if a.synthetic:
        synthetic(u, device)
        return 0
    if a.user_exception:
        planted_verdict = json.loads((OUT / "synthetic.json").read_text(encoding="utf-8"))["verdict"]
        mf.write_json(OUT / "exception.json", {"decision": a.user_exception, "planted_test": planted_verdict, "status": "exploratory whatever the scores", "written_at": mf.utc_now()})
    from src.tchin.gl.real3 import report

    report(u, *forecasts(u, device))
    return 0


if __name__ == "__main__":
    from src.tchin.gl import (
        run3,  # the module real3 imports, so both see the CONFIG and OUT that main sets
    )

    sys.exit(run3.main())
