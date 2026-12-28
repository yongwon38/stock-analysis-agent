"""B and C of run_fd with the true yearly top 100 as training stocks (configs/fd_full.yaml).

    python -m src.tchin.gl.run_full --panel    the member list
    python -m src.tchin.gl.run_full            fit, score, compare with the old list; needs the finished run_fd

Research evaluation, not an order path.
"""
# REQ: SPEC-§1.2-07, SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-04
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tchin.gl import run_ds as ds
from src.tchin.gl import run_fd as rf
from src.tchin.gl.data import load
from src.tchin.train import manifest as mf

CONFIG = Path("configs/fd_full.yaml")
SAMSUNG = "005930"


def true_ranks(ranks: pd.DataFrame, size: int = 100) -> pd.DataFrame:
    """The yearly list with ``rank_train`` = the plain rank: Samsung 0, the others 2, 3, ... in order; only ranks up to ``size``."""
    r = ranks[(ranks["rank"] <= size) | ranks["symbol"].eq(SAMSUNG)].sort_values(["year", "rank"], kind="mergesort").reset_index(drop=True)
    other = r["symbol"].ne(SAMSUNG)
    r["rank_train"] = np.where(other, other.groupby(r["year"]).cumsum() + 1, 0).astype(float)
    return r


def make_panel(c: dict) -> None:
    old, new = Path("data/clean") / c["panel"]["from"], Path("data/clean") / c["panel"]["name"]
    man = json.loads(Path(f"data/manifests/{old.name}_train.json").read_text("utf-8"))
    new.mkdir(parents=True, exist_ok=True)
    for f in ("own.parquet", "moves.parquet", "stocks.parquet"):
        shutil.copyfile(old / f, new / f)
    r = true_ranks(pd.read_parquet(old / "ranks.parquet"))
    r.to_parquet(new / "ranks.parquet", index=False)
    man["assets"] = {s: v | {"holdout": False} for s, v in man["assets"].items()}      # no stock is held out in this panel; panel_v2 keeps its own marks
    man |= {"ranks_sha256": mf.sha256_file(new / "ranks.parquet"), "own_sha256": mf.sha256_file(new / "own.parquet"), "made_from": old.name}
    Path(f"data/manifests/{new.name}_train.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), "utf-8")
    t = r[r["rank_train"] > 0]
    print("stocks a year", t.groupby("year").size().unique(), "in all", t["symbol"].nunique())


def full_base(c: dict, base: dict) -> dict:
    name = c["panel"]["name"]
    return base | {"panel": name, "clean": f"data/clean/{name}"}


def keys(u: rf.Setup, at: np.ndarray) -> pd.MultiIndex:
    row = u.inp.row[at]
    return pd.MultiIndex.from_arrays([u.day[at], np.array(u.d.store.symbols)[u.d.store.stock[row]]])


def effect(new: tuple, old: tuple, models, tests: int, split: int) -> pd.DataFrame:
    """New against old list on the same rows; each of ``new`` and ``old``: (Setup, rows of inp, forecasts)."""
    (u, at, F), (v, bt, G) = new, old
    a, b = keys(u, at), keys(v, bt)
    both = a.intersection(b)
    i, j = a.get_indexer(both), b.get_indexer(both)
    day, z, zo = u.day[at][i], u.z[u.inp.row[at[i]]], v.z[v.inp.row[bt[j]]]
    np.testing.assert_allclose(z, zo, atol=1e-6)
    me, member, rows = both.get_level_values(1) == SAMSUNG, u.member[at[i]] & v.member[bt[j]], []
    for who, m in (("common stocks", member), ("Samsung", me)):
        for q, h in enumerate(u.hs):
            ok = m & np.isfinite(z[:, q])
            loss = pd.DataFrame({k + s: ((z[:, q] - f[:, q]) ** 2)[ok] for k in models for s, f in ((" new", F[k][i]), (" old", G[k][j]))}).groupby(day[ok]).mean()
            rows += [{"on": who, "rows": int(ok.sum()), **ds.compare(loss, k + " new", k + " old", h, split, tests)} for k in models]
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    from src.tchin.models.baselines.deep import resolve_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", action="store_true")
    a = ap.parse_args(argv)
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if a.panel:
        make_panel(c)
        return 0
    rule, base, target, given = rf.read_config()
    old_at = np.load(rf.OUT / "artifacts" / "final.npz")
    G = {m: old_at[m] for m in old_at.files if m != "at"}
    d0, _ = load(base)
    v = rf.Setup(d0, rule, base, target, given)
    base = full_base(c, base)
    d, _ = load(base)
    assert d.dates[-1] < pd.Timestamp(rule["locked_from"])  # REQ: SPEC-§8.1-04
    u, out = rf.Setup(d, rule, base, target, given), Path(c["out"])
    print("stocks", len(u.trained), "training rows", int(u.member.sum()), flush=True)
    keep, rf.OUT = rf.OUT, out                                     # the windows of the new list go to their own folder
    try:
        at, F, logs = rf.forecasts(u, tuple(c["scored"]), resolve_device())
    finally:
        rf.OUT = keep
    w = base["window"]
    split, rows, Z = w["first_test"] + 8 * w["step"], [], u.z[u.inp.row]
    judged = [m for m in F if m not in ("R0", "KOSPI_only")]
    for j, h in enumerate(u.hs):
        loss = ds.day_losses(u, at, F, Z, j)
        rows += [ds.compare(loss, m, q, h, split, rule["judgement"]["tests"]) for m in judged for q in ("R0", "past_mean")]
    t = pd.DataFrame(rows)
    e = effect((u, at, F), (v, old_at["at"], G), ("B", "C"), c["judgement"]["tests"], split)
    scores, cash = ds.samsung(u, at, {m: f for m, f in F.items() if m != "R0"})
    verdict = {"effect": [f"{r['on']} {r['model']} h{r['h']}" for _, r in e.iterrows() if r["lo"] > 0 and r["first8"] > 0 and r["last9"] > 0],
               "stocks": {m: rf.stocks_pass(t, m) for m in judged}, "samsung": {m: ds.gate_2(scores, m, u.hs) for m in judged}}
    for name, table in {"stocks": t, "effect": e, "samsung": scores, "money": cash}.items():
        table.to_csv(out / f"{name}.csv", index=False)
    np.savez_compressed(out / "artifacts" / "final.npz", at=at, **F)
    mf.write_json(out / "manifest.json", {"verdict": verdict, "logs": {str(k): x for k, x in logs.items()}, "full_config": c, "full_config_sha256": mf.sha256_lf(CONFIG),
                                          "full_code_sha256": mf.sha256_lf(Path("src/tchin/gl/run_full.py")), **rf.stamp(u)})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
    print(e.round(5).to_string(index=False), "\n", t.round(5).to_string(index=False), "\n", scores.round(4).to_string(index=False), "\n", cash.round(3).to_string(index=False), "\n", json.dumps(verdict, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
