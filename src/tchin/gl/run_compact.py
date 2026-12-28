"""Few inputs with a meaning against the 430 of run_full, three learners on the same rows (configs/fd_compact.yaml).

    python -m src.tchin.gl.run_compact --time         seconds of one window, random labels
    python -m src.tchin.gl.run_compact --synthetic    planted signals; decides which models are scored
    python -m src.tchin.gl.run_compact                realized returns; needs the finished run_full

Research evaluation, not an order path. Finished windows are kept.
"""
# REQ: SPEC-§1.2-02, SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-04, SPEC-§8.1-07
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tchin.gl import compact as cp
from src.tchin.gl import fd, fd_chin, run_flow
from src.tchin.gl import run as g1
from src.tchin.gl import run_ds as ds
from src.tchin.gl import run_fd as rf
from src.tchin.gl import run_full as fu
from src.tchin.gl import sense as se
from src.tchin.gl.data import load
from src.tchin.train import manifest as mf

CONFIG, OUT, FULL = Path("configs/fd_compact.yaml"), Path("experiments/fd_compact"), Path("experiments/fd_full/artifacts")
SETS, LEARNERS, PARTS = ("B2", "B3", "B4"), ("ridge", "lgbm", "chin"), ("B", "C")
NAMES = tuple(f"{p}_{s}_{m}" for p in PARTS for s in SETS for m in LEARNERS)
GAPS = [f"gap{k}{v}" for v in ("", "_no_kospi") for k in (1, 5, 20)]
FLOW = ["foreign_net5", "foreign_net20", "inst_net5", "inst_net20", "both_net5_x_ret5"]


class Setup(run_flow.Setup):
    def __init__(self, c: dict, flow: dict, d, rule: dict, base: dict, target: dict, given: dict):
        super().__init__(flow, d, rule, base, target, given)
        g, s = given["inputs"], d.store
        self.compact, self.groups = c, list(c["groups"])
        series = [*g["macro"], *g["index"]]
        x = ds.raw_series(d, g)
        m = np.column_stack([x[{**g["macro"], **g["index"]}[q]].to_numpy(float) for q in series])
        self.day_in = cp.day_inputs(m, [[series.index(q) for q in v] for v in c["groups"].values()])
        rest = [i for i, q in enumerate(series) if q != "kospi"]
        self.gap = np.column_stack([cp.response_gap(self.ret, a, d.sd, s.start) for a in (m[s.day], m[s.day][:, rest])])
        i, day = self.inp, self.day
        both = i.x[:, i.name.index("foreign_net5_x_ret5")] + i.x[:, i.name.index("inst_net5_x_ret5")]
        add = [self.day_in[k][day] for k in ("factor", "shock", "level", "level_x_shock")] + [self.gap[i.row], both[:, None]]
        name = [f"{k}_{q}" for k in ("factor", "shock", "level", "level_x_shock") for q in self.groups] + GAPS + FLOW[-1:]
        k = len(name)
        self.inp = se.Inputs(i.row, np.column_stack([i.x, *add]).astype(np.float32), [*i.name, *name], np.concatenate([i.kind, np.repeat("compact", k)]),
                             np.concatenate([i.series, np.repeat("", k)]), np.concatenate([i.lag, np.full(k, -1)]))

    def sets(self, s: str) -> tuple[list[str], list[str]]:
        """(names with the plain penalty, names with the extra penalty)."""
        of = lambda k: [f"{k}_{q}" for q in self.groups]  # noqa: E731
        first = [*self.compact["inputs"]["own"], *of("factor")]
        more = [*GAPS, *of("shock"), *of("level"), *of("level_x_shock")]
        return first, {"B2": [], "B3": more, "B4": more + FLOW}[s]

    def pick(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        q = name.split("_")
        if len(q) == 3 and q[1] in SETS:
            return tuple(np.array([self.inp.name.index(v) for v in part], dtype=int) for part in self.sets(q[1]))
        return super().pick(name)


def design(u: Setup, s: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Columns and blocks of the CHIN on set ``s``."""
    col = lambda q: u.inp.x[:, u.inp.name.index(q)]  # noqa: E731
    of = lambda k: [col(f"{k}_{q}") for q in u.groups]  # noqa: E731
    state = [col(k) - m for k, m in u.rule["inputs"]["state_products"]["state"].items()]
    times = lambda a: [t * v for t in state for v in a]  # noqa: E731
    b = {"own returns": [col(q) for q in ("ret1", "ret5", "ret20", "ret60", "gap", "fall60")], "own volume": [col("volume60")],
         "own volatility": [col(q) for q in ("vol5", "vol60", "down60")], "factor": of("factor"), "state x factor": times(of("factor"))}
    if s != "B2":
        gaps = [col(q) for q in GAPS]
        b |= {"gap": gaps, "shock": of("shock"), "level": of("level"), "level x shock": of("level_x_shock"), "state x shock": times(of("shock")), "state x gap": times(gaps)}
    if s == "B4":
        b["flow"] = [col(q) for q in FLOW]
    return np.column_stack([v for q in b.values() for v in q]).astype(np.float32), np.repeat(np.arange(len(b)), [len(v) for v in b.values()]), list(b)


def window(u: Setup, k: int, Z: dict[str, np.ndarray], purges: list[int], device, chin: dict, names, designs: dict) -> tuple[dict, dict]:
    """{model: [rows, L]} and "at" for window k; ``Z`` {"B": label of the stock part, "C": label of the residual}; before window 0 only C."""
    start, end = rf.bounds(u, k)
    at = np.flatnonzero((u.day >= start) & (u.day < end))
    out, log = {"at": at}, {}
    masks, cfg = g1.label_masks(len(u.d.dates), start, u.base["window"]["search"], purges), u.rule["lgbm"]
    tw = getattr(u, "time_weight", None)
    by_part = (lambda part: tw(start - u.base["window"]["search"] if part == "fit" else start)) if tw else None
    for p in PARTS if k >= 0 else ("C",):
        ridge = tuple(m for m in names if m.startswith(p) and m.endswith("ridge"))
        if ridge:
            r, f, info = ds.window(u, k, Z[p], purges, ridge, device)
            assert np.array_equal(r, at)
            out, log = out | f, log | {m: v for m, v in info.items() if m != "variances"}
        for m in (m for m in names if m.startswith(p) and m.endswith("lgbm")):
            col = [i for i in np.concatenate(u.pick(m)) if not u.inp.name[i].startswith("level_x_shock")]
            got = [fd.boosted(u.inp.x[:, col], Z[p][:, q], u.day, u.member, masks, q, at, u.base["models"]["lgbm"], cfg["trees"], u.rule["seed"], time_weight=by_part) for q in range(len(purges))]
            out[m], log[f"{m}_trees"] = np.column_stack([f for f, _ in got]), [t for _, t in got]
    for s, (x, group, blocks) in designs.items():
        label = {f"{p}_{s}_chin": Z[p] for p in PARTS if f"{p}_{s}_chin" in names and (k >= 0 or p == "C")}
        if label:
            f, info = fd_chin.window(u, x, group, blocks, k, label, purges, device, chin)
            assert np.array_equal(f.pop("at"), at)
            out, log = out | f, log | info
    return out, log


# ------------------------------------------------------------------ planted signals


def planted(u: Setup, v: np.ndarray | None, draw: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(label [N], planted part [N], KOSPI label [n]): the noise of run_fd.planted plus ``v`` [N] with the share rho of the variance."""
    y, s, n = u.compact["synthetic"], u.d.store, len(u.d.dates)
    h, rng = y["horizon"], np.random.default_rng([draw, 2030])
    j, sums = u.hs.index(h), lambda e: (np.cumsum(e, 0)[h:] - np.cumsum(e, 0)[:-h]) / np.sqrt(h)
    zm, own = sums(rng.standard_normal(n + h)), sums(rng.standard_normal((n + h, len(s.symbols))))[s.day, s.stock]
    ok, noise = np.isfinite(u.z[:, j]), u.b[:, j] * zm[s.day] + own
    old, part = ok & u.members & (s.day < u.base["window"]["first_test"]), np.zeros(len(own))
    if v is not None:
        v = np.nan_to_num(v)
        v = np.clip(v, *np.quantile(v[old], [0.005, 0.995]))
        v = v - v[old].mean()
        part = np.sqrt(y["rho"] / (1 - y["rho"])) * noise[old].std() / v[old].std() * v
    return np.where(ok, noise + part, np.nan), np.where(ok, part, np.nan), np.where(np.isfinite(u.ym[:, j]), zm, np.nan)


def synthetic(u: Setup, device, chin: dict, designs: dict) -> dict:
    y, w = u.compact["synthetic"], u.base["window"]
    signal = {"gap": u.gap[:, GAPS.index("gap5")], "regime": u.day_in["level_x_shock"][u.d.store.day, u.groups.index("rate")], "none": None}
    cells = [(q, r) for q in y["draws"] for r in signal]
    made = [planted(u, signal[r], q) for q, r in cells]
    z, part, Zm = (np.column_stack([m[i] for m in made]) for i in range(3))
    purges, j, row, t = [y["horizon"]] * len(cells), u.hs.index(y["horizon"]), u.inp.row, time.perf_counter()
    r0 = np.nan_to_num(rf.r0_forecasts(u, z, purges, u.trained))
    print("R0 of each stock", round(time.perf_counter() - t), "s", flush=True)
    Z = {"B": (z - u.b[:, [j]] * Zm[u.d.store.day])[row], "C": rf.residual_label(u, z, r0)}
    parts, logs, rows = {}, {}, []
    for k in sorted({q for v in y["windows"] for q in (v - 1, v)}):
        t = time.perf_counter()
        names = NAMES if k in y["windows"] else tuple(m for m in NAMES if m[0] == "C")
        parts[k], logs[str(k)] = window(u, k, Z, purges, device, chin, names, designs)
        print("window", k, round(time.perf_counter() - t), "s", flush=True)
    C = {m: rf.shrink(u, parts, Z["C"], purges, m)[0] for m in NAMES if m[0] == "C"}
    for k in y["windows"]:
        at, (a, b) = parts[k]["at"], rf.bounds(u, k)
        masks = g1.label_masks(len(u.d.dates), a, w["search"], purges)
        kospi = np.column_stack([fd.market_ridge(u.day_x, Zm[:, q], masks, q, np.arange(a, b), u.c["ridge"]["alphas"])[0][u.day[at] - a] for q in range(len(cells))])
        for m in NAMES:
            f = C[m][k] if m[0] == "C" else u.b[row[at]][:, [j]] * kospi + parts[k][m]
            for q, (draw, r) in enumerate(cells):
                v, s = z[row[at], q], part[row[at], q]
                ok = np.isfinite(v) & u.member[at]
                rows.append({"model": m, "draw": draw, "signal": r, "window": k, "miss": ((s - f[:, q])[ok] ** 2).sum(), "s2": (s[ok] ** 2).sum(), "f2": (f[ok, q] ** 2).sum(), "y2": (v[ok] ** 2).sum()})
    t = pd.DataFrame(rows)
    g = t.groupby(["signal", "model"])[["miss", "s2", "f2", "y2"]].sum()
    g["recovery"], g["size"] = np.where(g["s2"] > 0, 1 - g["miss"] / g["s2"].where(g["s2"] > 0), np.nan), g["f2"] / g["y2"]
    ok = {}
    for m in NAMES:
        ok[m] = {"quiet": bool(g.loc[("none", m), "size"] <= y["gates"]["quiet"])}
        if m.split("_")[1] != "B2" and m.split("_")[2] in y["gates"]["recovery_of"]:      # B2 does not hold the planted input
            ok[m]["recovery"] = bool(g.loc[(y["gates"]["signal"], m), "recovery"] >= y["gates"]["recovery"])
    v = {"gates": ok, "scored": [m for m in NAMES if all(ok[m].values())]}
    t.to_csv(OUT / "synthetic_windows.csv", index=False)
    g.to_csv(OUT / "synthetic.csv")
    mf.write_json(OUT / "synthetic.json", {"verdict": v, "logs": logs, **stamp(u)})
    print(g[["recovery", "size"]].round(5).unstack(0).to_string(), "\n", json.dumps(v))
    return v


def stamp(u: Setup) -> dict:
    code = [Path("src/tchin/gl") / f for f in ("compact.py", "run_compact.py", "fd_chin.py", "run_flow.py", "run_full.py")]
    return {**rf.stamp(u), "compact_config": u.compact, "compact_config_sha256": mf.sha256_lf(CONFIG), "compact_code_sha256": {f.name: mf.sha256_lf(f) for f in code}}


# ------------------------------------------------------------------ realized returns


def questions(c: dict, names) -> list[tuple[str, str, str]]:
    """(question, model, against) with B1 = the models of run_full."""
    out = []
    for p in PARTS:
        for m in LEARNERS:
            one = lambda s: f"{p}_{s}_{m}"  # noqa: B023, E731
            out += [(q, one(a), one(b)) for q, a, b in (("smaller", "B2", "B1"), ("derived", "B3", "B2"), ("flow", "B4", "B3")) if one(a) in names and one(b) in names]
    return out


def main(argv: list[str] | None = None) -> int:
    from src.tchin.models.baselines.deep import resolve_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    read = lambda p: yaml.safe_load(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    c, flow, chin, (rule, base, target, given) = read(CONFIG), read(run_flow.CONFIG), read(fd_chin.CONFIG), rf.read_config()
    base = fu.full_base(read(fu.CONFIG), base)
    if not (a.time or a.synthetic):
        j = json.loads((OUT / "synthetic.json").read_text(encoding="utf-8")) if (OUT / "synthetic.json").exists() else {}
        if j.get("compact_config_sha256") != mf.sha256_lf(CONFIG):
            print("the planted test has not been run with these rules; realized returns are not used")
            return 1
    d, _ = load(base)
    assert d.dates[-1] < pd.Timestamp(rule["locked_from"])  # REQ: SPEC-§8.1-04
    u, device, w = Setup(c, flow, d, rule, base, target, given), resolve_device(), base["window"]
    lost = [d.store.symbols[i] for i in u.trained if not run_flow.raw_file(flow, d.store.symbols[i]).exists()]
    print("inputs", u.inp.x.shape, "stocks", len(u.trained), "without a flow file", len(lost), "missing gap5", round(float(np.isnan(u.gap[u.members][:, 1]).mean()), 4), flush=True)
    if lost and not a.time:
        print("collect the flows first: panel_flow --full")
        return 1
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
    designs, row = {s: design(u, s) for s in SETS}, u.inp.row
    if a.time:
        z = np.where(np.isfinite(u.z), np.random.default_rng(99).standard_normal(u.z.shape), np.nan)[row]
        for some in ("ridge", "lgbm", "chin"):
            t = time.perf_counter()
            window(u, 16, {"B": z, "C": z}, u.hs, device, chin, tuple(m for m in NAMES if m.endswith(some)), designs)
            print("window 16", some, round(time.perf_counter() - t, 1), "s", flush=True)
        return 0
    if a.synthetic:
        synthetic(u, device, chin, designs)
        return 0
    names = tuple(j["verdict"]["scored"])
    old = lambda k: rf.kept(FULL / k, lambda: (_ for _ in ()).throw(SystemExit("run_full first")))[0]  # noqa: E731
    mu = old("r0.npz")["mu"]
    r0 = np.where(np.isfinite(mu), (mu - u.mean) / u.unit, 0.0)
    Z = {"B": u.zu[row], "C": rf.residual_label(u, (u.y - u.mean) / u.unit, r0)}
    g = given["inputs"]
    wide = fd_chin.design(u.inp.name, u.inp.x, [*g["macro"], *g["index"]], list(g["level"]), chin)
    key, parts, logs = mf.sha256_lf(CONFIG) + mf.sha256_lf(rf.CONFIG) + mf.sha256_lf(fd_chin.CONFIG), {}, {}
    last = (len(d.dates) - 1 - w["first_test"]) // w["step"]
    for k in range(-1, last + 1):
        npz, js = OUT / "artifacts" / f"window_{k:02d}.npz", OUT / "artifacts" / f"window_{k:02d}.json"
        full = old(f"window_{k:02d}.npz")
        if not js.exists():
            t = time.perf_counter()
            some, log = window(u, k, Z, u.hs, device, chin, names, designs)
            more, info = fd_chin.window(u, *wide, k, {f"{p}_B1_chin": Z[p] for p in (PARTS if k >= 0 else ("C",))}, u.hs, device, chin)
            assert np.array_equal(more["at"], some["at"])
            np.savez_compressed(npz, **{**some, **more})
            js.write_text(json.dumps({"key": key, "log": log | info}), encoding="utf-8")
            print("window", k, round(time.perf_counter() - t), "s", flush=True)
        q = json.loads(js.read_text(encoding="utf-8"))
        if q["key"] != key:
            raise SystemExit(f"{js} belongs to other rules")
        z = np.load(npz)
        assert np.array_equal(z["at"], full["at"])
        parts[k], logs[k] = {m: z[m] for m in z.files} | {n: full[o] for n, o in (("B_B1_ridge", "B"), ("B_B1_lgbm", "B_lgbm"), ("C_B1_ridge", "C"), ("C_B1_lgbm", "C_lgbm"), ("kospi", "kospi")) if o in full}, q["log"]
    ks = range(last + 1)
    at = np.concatenate([parts[k]["at"] for k in ks])
    every = tuple(f"{p}_B1_{m}" for p in PARTS for m in LEARNERS) + names
    kospi, F = u.b[row[at]] * np.concatenate([parts[k]["kospi"] for k in ks]), {"R0_same": r0[row[at]]}
    for m in every:
        if m[0] == "B":
            F[m] = kospi + np.concatenate([parts[k][m] for k in ks])
        else:
            f, logs[f"alpha_{m}"] = rf.shrink(u, parts, Z["C"], u.hs, m)
            F[m] = F["R0_same"] + np.concatenate([f[k] for k in ks])
    first, step, rows, table = w["first_test"], w["step"], [], []
    late = first + flow["windows"][0] * step
    for i, h in enumerate(u.hs):
        loss = ds.day_losses(u, at, F, u.z[row], i)
        for q, m, b in questions(c, every):
            part, split = (loss[loss.index >= late], late + 8 * step) if q == "flow" else (loss, first + 8 * step)
            rows.append({"question": q, **ds.compare(part, m, b, h, split, c["judgement"]["tests"])})
        table += [ds.compare(loss, m, b, h, first + 8 * step, 36) for m in every for b in ("R0_same", "past_mean")]
    e, t = pd.DataFrame(rows), pd.DataFrame(table)
    scores, cash = ds.samsung(u, at, {m: f for m, f in F.items() if m != "R0_same"})
    v = copy.copy(u)
    v.base = base | {"window": w | {"first_test": late}}
    keep = u.day[at] >= late
    recent, _ = ds.samsung(v, at[keep], {m: f[keep] for m, f in F.items() if m.split("_")[1] in ("B3", "B4")})
    t["against"] = t["against"].replace("R0_same", "R0")
    good = e[(e["lo"] > 0) & (e["first8"] > 0) & (e["last9"] > 0)]
    judged = [m for m in names if m.split("_")[1] != "B2"]
    verdict = {"questions": [f"{q}: {m} h{h}" for q, m, h in zip(good["question"], good["model"], good["h"], strict=True)],
               "stocks": {m: rf.stocks_pass(t, m) for m in judged}, "samsung": {m: ds.gate_2(scores, m, u.hs) for m in judged}}
    for n, x in {"questions": e, "stocks": t, "samsung": scores, "samsung_flow_windows": recent, "money": cash}.items():
        x.to_csv(OUT / f"{n}.csv", index=False)
    np.savez_compressed(OUT / "artifacts" / "final.npz", at=at, **F)
    mf.write_json(OUT / "manifest.json", {"verdict": verdict, "logs": {str(k): x for k, x in logs.items()}, "scored": list(names), **stamp(u)})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    print(e.round(5).to_string(index=False), "\n", t.round(5).to_string(index=False), "\n", scores.round(4).to_string(index=False), "\n", cash.round(3).to_string(index=False), "\n", json.dumps(verdict, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
