"""More weight on recent training days, everything else as run_compact on set B3 (configs/fd_recency.yaml).

    python -m src.tchin.gl.run_recency --time         seconds of one window, random labels
    python -m src.tchin.gl.run_recency --synthetic    planted signals; decides which models are scored
    python -m src.tchin.gl.run_recency                realized returns; needs the finished run_compact

Research evaluation, not an order path. Finished windows are kept.
"""
# REQ: SPEC-§1.2-02, SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-04, SPEC-§8.1-07
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tchin.gl import fd, fd_chin, run_flow
from src.tchin.gl import run as g1
from src.tchin.gl import run_compact as rc
from src.tchin.gl import run_ds as ds
from src.tchin.gl import run_fd as rf
from src.tchin.gl import run_full as fu
from src.tchin.gl.data import load
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/fd_recency.yaml"), Path("experiments/fd_recency")
MAIN = "W4"


def day_weights(n: int, rule: dict):
    """f(end) -> [n] weight of each day for a training part that ends before day ``end``; age 0 = day end - 1."""
    def weight(end: int) -> np.ndarray:
        age = end - 1 - np.arange(n)
        return np.where(age < rule["last"], 1.0, 0.0) if "last" in rule else 2.0 ** (-np.maximum(age, 0) / rule["half_life"])
    return weight


def days_left(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w**2).sum())


# ------------------------------------------------------------------ R0 with weights


def weighted_linear(fit, half_life: float, z: np.ndarray, target: np.ndarray, cfg: dict) -> np.ndarray:
    """``fit`` on rows scaled by the root of their weight (mean one); the last row is the newest."""
    w = 2.0 ** (-np.arange(len(z))[::-1] / half_life)
    w = np.sqrt(w / w.mean())
    return fit(z * w[:, None], target * w, cfg)


def _one(job):
    from src.tchin.ra import run as rr

    half_life, rest = job
    plain = rr.ln.fit_linear
    rr.ln.fit_linear = partial(weighted_linear, plain, half_life)      # in this worker process, for this call only
    try:
        return fd._one_r0(rest)
    finally:
        rr.ln.fit_linear = plain


def weighted_r0(u: rf.Setup, half_life: float, workers: int = 12) -> np.ndarray:
    """The R0 of every stock with weighted fits; same inputs, grid and rows as run_fd.r0_forecasts."""
    old = fd.each_r0

    def each(grid, X, Y, hs, _workers):
        with ProcessPoolExecutor(workers) as ex:
            return list(ex.map(_one, [(half_life, (grid, x, y, hs)) for x, y in zip(X, Y, strict=True)], chunksize=2))

    fd.each_r0 = each
    try:
        return rf.r0_forecasts(u, u.y, u.hs, np.append(u.trained, u.d.store.target))
    finally:
        fd.each_r0 = old


# ------------------------------------------------------------------ windows


def names_of(c: dict, w: str) -> tuple[str, ...]:
    return tuple(f"{p}_{c['inputs']}_{m}" for p in rc.PARTS for m in (rc.LEARNERS if w in ("W0", MAIN) else c["learners"]["others"]))


def window(u: rc.Setup, c: dict, k: int, Z: dict, purges, device, chin: dict, designs: dict, which) -> tuple[dict, dict]:
    """{"W4 B_B3_ridge": [rows, L], ...} and "at"."""
    out, log = {}, {}
    for w in which:
        u.time_weight = None if w == "W0" else day_weights(len(u.d.dates), c["weights"][w])
        try:
            names = tuple(m for m in names_of(c, w) if k >= 0 or m[0] == "C")
            f, info = rc.window(u, k, Z, purges, device, chin, names, designs if any(m.endswith("chin") for m in names) else {})
        finally:
            u.time_weight = None
        out["at"] = f.pop("at")
        out |= {f"{w} {m}": v for m, v in f.items()}
        log |= {f"{w} {m}": v for m, v in info.items()}
    return out, log


def synthetic(u: rc.Setup, c: dict, device, chin: dict, designs: dict) -> dict:
    y, n, s, which = c["synthetic"], len(u.d.dates), u.d.store, ("W0", MAIN)
    more = u.compact["synthetic"]
    gap = u.gap[:, rc.GAPS.index("gap5")]
    path = np.linspace(-1, 1, n)[s.day]
    signal = {"stable": gap, "drift": gap * path, "none": None}
    cells = [(q, r) for q in y["draws"] for r in signal]
    made = [rc.planted(u, signal[r], q) for q, r in cells]
    z, part, Zm = (np.column_stack([m[i] for m in made]) for i in range(3))
    purges, j, row, t = [more["horizon"]] * len(cells), u.hs.index(more["horizon"]), u.inp.row, time.perf_counter()
    r0 = np.nan_to_num(rf.r0_forecasts(u, z, purges, u.trained))
    print("R0 of each stock", round(time.perf_counter() - t), "s", flush=True)
    Z = {"B": (z - u.b[:, [j]] * Zm[s.day])[row], "C": rf.residual_label(u, z, r0)}
    parts, logs, rows = {}, {}, []
    for k in sorted({q for v in more["windows"] for q in (v - 1, v)}):
        t = time.perf_counter()
        parts[k], logs[str(k)] = window(u, c, k, Z, purges, device, chin, designs, which)
        print("window", k, round(time.perf_counter() - t), "s", flush=True)
    every = [f"{w} {m}" for w in which for m in names_of(c, w)]
    C = {m: rf.shrink(u, parts, Z["C"], purges, m)[0] for m in every if m.split()[1][0] == "C"}
    for k in more["windows"]:
        at, (a, b) = parts[k]["at"], rf.bounds(u, k)
        masks = g1.label_masks(n, a, u.base["window"]["search"], purges)
        kospi = np.column_stack([fd.market_ridge(u.day_x, Zm[:, q], masks, q, np.arange(a, b), u.c["ridge"]["alphas"])[0][u.day[at] - a] for q in range(len(cells))])
        for m in every:
            f = C[m][k] if m in C else u.b[row[at]][:, [j]] * kospi + parts[k][m]
            for q, (draw, r) in enumerate(cells):
                v, p = z[row[at], q], part[row[at], q]
                ok = np.isfinite(v) & u.member[at]
                rows.append({"model": m, "draw": draw, "signal": r, "window": k, "miss": ((p - f[:, q])[ok] ** 2).sum(), "s2": (p[ok] ** 2).sum(), "f2": (f[ok, q] ** 2).sum(), "y2": (v[ok] ** 2).sum()})
    t = pd.DataFrame(rows)
    g = t.groupby(["signal", "model"])[["miss", "s2", "f2", "y2"]].sum()
    g["recovery"], g["size"] = np.where(g["s2"] > 0, 1 - g["miss"] / g["s2"].where(g["s2"] > 0), np.nan), g["f2"] / g["y2"]
    ok = {}
    for m in names_of(c, MAIN):
        q = f"{MAIN} {m}"
        ok[m] = {"quiet": bool(g.loc[("none", q), "size"] <= y["gates"]["quiet"])}
        if m.split("_")[2] in y["gates"]["recovery_of"]:
            ok[m]["recovery"] = bool(g.loc[(y["gates"]["signal"], q), "recovery"] >= y["gates"]["recovery"])
    v = {"gates": ok, "scored": [m for m in ok if all(ok[m].values())]}
    t.to_csv(OUT / "synthetic_windows.csv", index=False)
    g.to_csv(OUT / "synthetic.csv")
    mf.write_json(OUT / "synthetic.json", {"verdict": v, "logs": logs, **stamp(u, c)})
    print(g[["recovery", "size"]].round(5).unstack(0).to_string(), "\n", json.dumps(v))
    return v


def stamp(u: rc.Setup, c: dict) -> dict:
    return {**rc.stamp(u), "recency_config": c, "recency_config_sha256": mf.sha256_lf(CONFIG), "recency_code_sha256": mf.sha256_lf(Path("src/tchin/gl/run_recency.py"))}


# ------------------------------------------------------------------ realized returns


def main(argv: list[str] | None = None) -> int:
    from src.tchin.models.baselines.deep import resolve_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    read = lambda p: yaml.safe_load(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    c, compact, flow, chin, (rule, base, target, given) = read(CONFIG), read(rc.CONFIG), read(run_flow.CONFIG), read(fd_chin.CONFIG), rf.read_config()
    if not (a.time or a.synthetic):
        j = json.loads((OUT / "synthetic.json").read_text(encoding="utf-8")) if (OUT / "synthetic.json").exists() else {}
        if j.get("recency_config_sha256") != mf.sha256_lf(CONFIG):
            print("the planted test has not been run with these rules; realized returns are not used")
            return 1
    base = fu.full_base(read(fu.CONFIG), base)
    d, _ = load(base)
    assert d.dates[-1] < pd.Timestamp(rule["locked_from"])  # REQ: SPEC-§8.1-04
    u, device, w = rc.Setup(compact, flow, d, rule, base, target, given), resolve_device(), base["window"]
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
    designs, row = {c["inputs"]: rc.design(u, c["inputs"])}, u.inp.row
    others = [x for x in c["weights"] if x not in ("W0", MAIN)]
    if a.time:
        z = np.where(np.isfinite(u.z), np.random.default_rng(99).standard_normal(u.z.shape), np.nan)[row]
        for some in ([MAIN], others):
            t = time.perf_counter()
            window(u, c, 16, {"B": z, "C": z}, u.hs, device, chin, designs, some)
            print("window 16", some, round(time.perf_counter() - t, 1), "s", flush=True)
        return 0
    if a.synthetic:
        synthetic(u, c, device, chin, designs)
        return 0
    scored = tuple(j["verdict"]["scored"])
    final = json.loads((rc.OUT / "manifest.json").read_text(encoding="utf-8"))
    assert final["compact_config_sha256"] == mf.sha256_lf(rc.CONFIG)
    done = np.load(rc.OUT / "artifacts" / "final.npz")
    mu = np.load(rc.FULL / "r0.npz")["mu"]
    r0 = np.where(np.isfinite(mu), (mu - u.mean) / u.unit, 0.0)
    Z = {"B": u.zu[row], "C": rf.residual_label(u, (u.y - u.mean) / u.unit, r0)}
    key, parts, logs = mf.sha256_lf(CONFIG) + mf.sha256_lf(rc.CONFIG) + mf.sha256_lf(rf.CONFIG), {}, {}

    def kept(name: str, make):
        npz, js = OUT / "artifacts" / f"{name}.npz", OUT / "artifacts" / f"{name}.json"
        if not js.exists():
            t = time.perf_counter()
            out, log = make()
            np.savez_compressed(npz, **out)
            js.write_text(json.dumps({"key": key, "log": log}), encoding="utf-8")
            print(name, round(time.perf_counter() - t), "s", flush=True)
        q = json.loads(js.read_text(encoding="utf-8"))
        if q["key"] != key:
            raise SystemExit(f"{js} belongs to other rules")
        z = np.load(npz)
        return {k: z[k] for k in z.files}, q["log"]

    heavy = kept("r0_w4", lambda: ({"mu": weighted_r0(u, c["weights"][MAIN]["half_life"])}, {}))[0]["mu"]
    heavy = np.where(np.isfinite(heavy), (heavy - u.mean) / u.unit, 0.0)
    last = (len(d.dates) - 1 - w["first_test"]) // w["step"]
    for k in range(-1, last + 1):
        parts[k], logs[k] = kept(f"window_{k:02d}", lambda: window(u, c, k, Z, u.hs, device, chin, designs, [MAIN, *others]))  # noqa: B023
    ks = range(last + 1)
    at = np.concatenate([parts[k]["at"] for k in ks])
    assert np.array_equal(at, done["at"])
    kospi = u.b[row[at]] * np.concatenate([np.load(rc.FULL / f"window_{k:02d}.npz")["kospi"] for k in ks])
    F = {"R0_same": r0[row[at]], f"R0_{MAIN}": heavy[row[at]]}
    F |= {f"W0 {m}": done[m] for m in names_of(c, "W0") if m in done.files}
    for x in (MAIN, *others):
        for m in names_of(c, x):
            if x == MAIN and m not in scored:
                continue
            n = f"{x} {m}"
            if m[0] == "B":
                F[n] = kospi + np.concatenate([parts[k][n] for k in ks])
            else:
                f, logs[f"alpha {n}"] = rf.shrink(u, parts, Z["C"], u.hs, n)
                F[n] = F["R0_same"] + np.concatenate([f[k] for k in ks])
    split, tests, rows, table = w["first_test"] + 8 * w["step"], c["judgement"]["tests"], [], []
    for i, h in enumerate(u.hs):
        loss = ds.day_losses(u, at, F, u.z[row], i)
        pairs = [(f"R0_{MAIN}", "R0_same")] + [(m, "W0 " + m.split()[1]) for m in F if m[0] == "W" and not m.startswith("W0") and "W0 " + m.split()[1] in F]
        rows += [{"main": m.startswith(MAIN) or m.startswith("R0"), **ds.compare(loss, m, b, h, split, tests)} for m, b in pairs]
        table += [ds.compare(loss, m, b, h, split, rule["judgement"]["tests"]) for m in F if m != "R0_same" for b in ("R0_same", "past_mean")]
    e, t = pd.DataFrame(rows), pd.DataFrame(table)
    t["against"] = t["against"].replace("R0_same", "R0")
    scores, cash = ds.samsung(u, at, {m: f for m, f in F.items() if m != "R0_same"})
    left = pd.DataFrame([{"window": k, "test_from": str(d.dates[rf.bounds(u, k)[0]].date()), "W0": rf.bounds(u, k)[0]} | {x: days_left(day_weights(len(d.dates), c["weights"][x])(rf.bounds(u, k)[0])[: rf.bounds(u, k)[0]]) for x in (*others, MAIN)} for k in ks])
    good = e[e["main"] & (e["lo"] > 0) & (e["first8"] > 0) & (e["last9"] > 0)]
    judged = [f"R0_{MAIN}", *(f"{MAIN} {m}" for m in scored)]
    verdict = {"weight_helps": [f"{m} h{h}" for m, h in zip(good["model"], good["h"], strict=True)], "stocks": {m: rf.stocks_pass(t, m) for m in judged}, "samsung": {m: ds.gate_2(scores, m, u.hs) for m in judged}}
    for n, x in {"weights": e, "stocks": t, "samsung": scores, "money": cash, "days_left": left.round(0)}.items():
        x.to_csv(OUT / f"{n}.csv", index=False)
    np.savez_compressed(OUT / "artifacts" / "final.npz", at=at, **{m.replace(" ", "|"): f for m, f in F.items()})
    mf.write_json(OUT / "manifest.json", {"verdict": verdict, "logs": {str(k): x for k, x in logs.items()}, "scored": list(scored), **stamp(u, c)})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    print(e.round(5).to_string(index=False), "\n", t.round(5).to_string(index=False), "\n", scores.round(4).to_string(index=False), "\n", cash.round(3).to_string(index=False), "\n", left.round(0).to_string(index=False), "\n", json.dumps(verdict, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
