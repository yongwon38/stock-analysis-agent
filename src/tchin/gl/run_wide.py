"""B of run_fd trained on the yearly top 300 stocks, all years or recent years only (configs/fd_wide.yaml).

    python -m src.tchin.gl.run_wide --panel    the 300 stocks a year: inputs and labels
    python -m src.tchin.gl.run_wide --check    K0 again on the last window: the code gives the saved forecasts
    python -m src.tchin.gl.run_wide --time     seconds of the first and the last window, random labels
    python -m src.tchin.gl.run_wide            fit K1-K3, score them on the rows of K0

Research evaluation, not an order path. Finished windows are kept.
"""
# REQ: SPEC-§1.2-02, SPEC-§1.2-07, SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-04, SPEC-§8.1-07
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tchin.data.panel_dataset import build
from src.tchin.gl import fd
from src.tchin.gl import run as g1
from src.tchin.gl import run_ds as ds
from src.tchin.gl import run_fd as rf
from src.tchin.gl import run_full as fu
from src.tchin.gl.data import load
from src.tchin.gl.run_recency import day_weights
from src.tchin.train import manifest as mf

CONFIG = Path("configs/fd_wide.yaml")
MODELS = ("B_lgbm", "B")


def make_panel(p: dict) -> None:
    table, ranks, meta = build(p["raw"], p["snapshot"], max_rank=p["size"], holdout=lambda s: False)
    ranks = fu.true_ranks(ranks, p["size"])
    out = Path("data/clean") / p["name"]
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "own.parquet", index=False)
    ranks.to_parquet(out / "ranks.parquet", index=False)
    for f in ("moves.parquet", "stocks.parquet"):
        shutil.copyfile(Path("data/clean") / p["raw"] / f, out / f)
    meta |= {"own_sha256": mf.sha256_file(out / "own.parquet"), "ranks_sha256": mf.sha256_file(out / "ranks.parquet"), "made_from": p["raw"]}
    Path(f"data/manifests/{p['name']}_train.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    t = ranks[ranks["rank_train"] > 0]
    gone = t["symbol"].map({s: m["status"] for s, m in meta["assets"].items()}) == "delisted"
    print("rows", len(table), "stocks a year", sorted(t.groupby("year").size().unique()), "in all", t["symbol"].nunique(), "delisted", t["symbol"][gone].nunique())


def wide_base(c: dict, base: dict) -> dict:
    name = c["panel"]["name"]
    return base | {"panel": name, "clean": f"data/clean/{name}", "universe": base["universe"] | {"size": c["panel"]["size"]}}


def same_as_all(run: dict, start: int) -> bool:
    """The run drops no training day of a window whose test starts on day ``start``."""
    return "last" not in run or start <= run["last"]


def window(u: rf.Setup, k: int, Z: np.ndarray, run: dict, device) -> tuple[dict, dict]:
    """{"at", "B", "B_lgbm"}: the stock part on the rows of window k."""
    start, end = rf.bounds(u, k)
    n, search = len(u.d.dates), u.base["window"]["search"]
    weight = None if same_as_all(run, start) else day_weights(n, run)
    u.time_weight = weight
    try:
        at, f, info = ds.window(u, k, Z, u.hs, ("B",), device)
    finally:
        u.time_weight = None
    masks, log = g1.label_masks(n, start, search, u.hs), {m: v for m, v in info.items() if m != "variances"}
    x, part = u.inp.x[:, np.concatenate(u.pick("B_plain"))], None
    if weight:
        def part(p):
            return weight(start - search if p == "fit" else start)
    got = [fd.boosted(x, Z[:, q], u.day, u.member, masks, q, at, u.base["models"]["lgbm"], u.rule["lgbm"]["trees"], u.rule["seed"], time_weight=part) for q in range(Z.shape[1])]
    return {"at": at, "B": f["B"], "B_lgbm": np.column_stack([a for a, _ in got])}, log | {"trees": [t for _, t in got]}


def on_rows(u: rf.Setup, at: np.ndarray, f: np.ndarray, v: rf.Setup, bt: np.ndarray) -> np.ndarray:
    """The forecasts ``f`` of (u, at) on the rows (v, bt); every one of them must be there with the same label."""
    i = fu.keys(u, at).get_indexer(fu.keys(v, bt))
    if (i < 0).any():
        raise ValueError(f"{(i < 0).sum()} scored rows have no forecast")
    np.testing.assert_allclose(u.zu[u.inp.row[at[i]]], v.zu[v.inp.row[bt]], atol=1e-6)
    return f[i]


def main(argv: list[str] | None = None) -> int:
    from src.tchin.models.baselines.deep import resolve_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for q in ("panel", "check", "time"):
        ap.add_argument(f"--{q}", action="store_true")
    a = ap.parse_args(argv)
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if a.panel:
        make_panel(c["panel"])
        return 0
    (rule, base, target, given), device, t0 = rf.read_config(), resolve_device(), time.perf_counter()
    old = Path(c["reference"])
    assert json.loads((old / "manifest.json").read_text(encoding="utf-8"))["config_sha256"] == mf.sha256_lf(rf.CONFIG)
    narrow = fu.full_base(yaml.safe_load(fu.CONFIG.read_text(encoding="utf-8")), base)

    def setup(b):
        d, _ = load(b)
        assert d.dates[-1] < pd.Timestamp(rule["locked_from"])  # REQ: SPEC-§8.1-04
        return rf.Setup(d, rule, b, target, given)

    if a.check:
        v = setup(narrow)
        out, _ = window(v, 16, v.zu[v.inp.row], c["runs"]["K0"], device)
        saved = np.load(old / "artifacts" / "window_16.npz")
        assert np.array_equal(out["at"], saved["at"])
        print({m: float(np.abs(out[m] - saved[m]).max()) for m in MODELS})
        return 0
    u, w = setup(wide_base(c, base)), base["window"]
    assert u.d.store.target not in u.trained
    n, runs, size = len(u.d.dates), {k: r for k, r in c["runs"].items() if k != "K0"}, u.member.sum()
    print("inputs", u.inp.x.shape, "stocks", len(u.trained), "training rows", int(size), round(time.perf_counter() - t0), "s", flush=True)
    Z = u.zu[u.inp.row]
    if a.time:
        z = np.where(np.isfinite(Z), np.random.default_rng(99).standard_normal(Z.shape), np.nan)
        for k in (0, 16):
            for name, run in runs.items():
                t = time.perf_counter()
                window(u, k, z, run, device)
                print("window", k, name, round(time.perf_counter() - t, 1), "s", flush=True)
        return 0
    out = Path(c["out"])
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
    key, parts, logs = mf.sha256_lf(CONFIG) + mf.sha256_lf(rf.CONFIG), {r: [] for r in runs}, {}
    for k in range((n - 1 - w["first_test"]) // w["step"] + 1):
        for name, run in runs.items():
            if name != "K1" and same_as_all(run, rf.bounds(u, k)[0]):
                parts[name].append(parts["K1"][k])
                continue
            npz = out / "artifacts" / f"{name}_{k:02d}.npz"
            js = npz.with_suffix(".json")
            if not js.exists():
                t = time.perf_counter()
                f, log = window(u, k, Z, run, device)
                np.savez_compressed(npz, **f)
                js.write_text(json.dumps({"key": key, "log": log, "seconds": time.perf_counter() - t}), encoding="utf-8")
                print(name, k, round(time.perf_counter() - t), "s", flush=True)
            j = json.loads(js.read_text(encoding="utf-8"))
            if j["key"] != key:
                raise SystemExit(f"{js} belongs to other rules")
            logs[f"{name}/{k}"] = j["log"]
            with np.load(npz) as q:
                parts[name].append({m: q[m] for m in q.files})
    v, saved = setup(narrow), np.load(old / "artifacts" / "final.npz")
    at = saved["at"]
    F = {"R0": saved["R0"]} | {f"K0 {m}": saved[m] for m in MODELS}
    for name, p in parts.items():
        rows = np.concatenate([q["at"] for q in p])
        F |= {f"{name} {m}": saved["KOSPI_only"] + on_rows(u, rows, np.concatenate([q[m] for q in p]), v, at) for m in MODELS}
    split, tests, effect, table, z = w["first_test"] + 8 * w["step"], c["judgement"]["tests"], [], [], v.z[v.inp.row]
    me = v.d.store.stock[v.inp.row[at]] == v.d.store.target
    for j, h in enumerate(v.hs):
        loss = ds.day_losses(v, at, F, z, j)
        ok = me & np.isfinite(z[at, j])
        own = pd.DataFrame({m: (z[at, j] - f[:, j])[ok] ** 2 for m, f in F.items()}, index=v.day[at][ok])
        for who, q in (("99 stocks", loss), ("Samsung", own)):
            effect += [{"on": who, "main": r == "K1", **ds.compare(q, f"{r} {m}", f"{b} {m}", h, split, tests)} for m in MODELS for r, b in (("K1", "K0"), ("K2", "K0"), ("K3", "K0"), ("K2", "K1"), ("K3", "K1"))]
        table += [ds.compare(loss, m, b, h, split, rule["judgement"]["tests"]) for m in F if m != "R0" for b in ("R0", "past_mean")]
    e, t = pd.DataFrame(effect), pd.DataFrame(table)
    scores, cash = ds.samsung(v, at, {m: f for m, f in F.items() if m != "R0"})
    good = e[(e["on"] == "99 stocks") & e["main"] & (e["lo"] > 0) & (e["first8"] > 0) & (e["last9"] > 0)]
    judged = [m for m in F if m != "R0"]
    verdict = {"more_stocks_help": [f"{m} h{h}" for m, h in zip(good["model"], good["h"], strict=True)], "stocks": {m: rf.stocks_pass(t, m) for m in judged}, "samsung": {m: ds.gate_2(scores, m, v.hs) for m in judged}}
    for name, x in {"effect": e, "stocks": t, "samsung": scores, "money": cash}.items():
        x.to_csv(out / f"{name}.csv", index=False)
    np.savez_compressed(out / "artifacts" / "final.npz", at=at, **{m.replace(" ", "|"): f for m, f in F.items()})
    mf.write_json(out / "manifest.json", {"verdict": verdict, "logs": logs, "wide_config": c, "wide_config_sha256": mf.sha256_lf(CONFIG), "wide_code_sha256": mf.sha256_lf(Path("src/tchin/gl/run_wide.py")),
                                          "training": {"stocks": len(u.trained), "rows": int(size), "rows_K0": int(v.member.sum())}, **rf.stamp(u)})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
    print(e.round(5).to_string(index=False), "\n", t.round(5).to_string(index=False), "\n", scores.round(4).to_string(index=False), "\n", cash.round(3).to_string(index=False), "\n", json.dumps(verdict, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
