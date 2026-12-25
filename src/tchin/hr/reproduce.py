"""D0: the saved R0 and R1-sparse again on the same days, groups and seed (HR-SPEC §10, §12).

    python -m src.tchin.hr.reproduce

New folders are written; the saved results are only read. Also: which step switched R1-sparse off (penalty or shrinkage)
and which days made its 120-day result.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf

SETS = {"g22": (Path("configs/ra_tchin_g22.yaml"), Path("experiments/ra_tchin_g22")),
        "g33": (rr.CONFIG, Path("experiments/ra_tchin"))}
# the saved 22-group R1-sparse with today's code (past-only preprocessing inside the penalty choice); the 33-group one was
# saved before that correction, so it is not expected to match
CURRENT = {("g22", "R1-sparse"): Path("experiments/ra_tchin_codex_inner_preprocessing/real")}
OUT = Path("experiments/hr_chin_d0")
MODELS = ["R0", "R1-sparse"]


def off_reason(raw: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Per horizon: windows where the penalty left no pair/main term, and where terms were left but lambda is 0."""
    # REQ: HR-SPEC-§4.3 (penalty or shrinkage?)
    g = test.groupby(["h", "fold"]).agg(moves=("chin", lambda x: float(np.abs(x).max())), lam=("lam_c", "first"))
    return g.assign(penalty=g["moves"] < 1e-12, shrink=(g["moves"] >= 1e-12) & (g["lam"] == 0)).groupby("h").agg(
        windows=("lam", "size"), off_by_penalty=("penalty", "sum"), off_by_shrinkage=("shrink", "sum"),
        active=("lam", lambda x: int((x > 0).sum())))


def main() -> int:
    rows, reasons, days = [], [], []
    for name, (config, saved) in SETS.items():
        out = OUT / name
        (out / "artifacts" / "folds").mkdir(parents=True, exist_ok=True)
        rr._STATE.clear()  # the runner keeps the inputs of its first config for the whole process
        rr.run(MODELS, out, list(range(17)), 1, config)
        want = rr.config_hash(rr.load_config(config))
        if any(rr.load_log(out, m, k)["config_hash"] != want for m in MODELS for k in range(17)):
            raise ValueError(f"{out} was made with other inputs")
        ctx = rr.context(rr.load_config(config))
        begin = {f.fold_id: rr.bounds(f, rr.load_config(config))[2] for f in ctx.folds}
        for m in MODELS:
            old = CURRENT.get((name, m), saved)
            a, b = (rr.collect(q, m, list(range(17))).sort_values(["segment", "h", "pos"]) for q in (out, old))
            same = len(a) == len(b) and (a["pos"].to_numpy() == b["pos"].to_numpy()).all()
            ca, cb = rr.calibrate(a, begin), rr.calibrate(b, begin)
            for h in ctx.horizons:
                p, q = (x[(x["h"] == h) & x["y"].notna()] for x in (ca, cb))
                r2 = lambda t: 1 - ((t["y"] - t["mu"]) ** 2).sum() / ((t["y"] - t["m"]) ** 2).sum()  # noqa: E731
                rows.append({"inputs": name, "model": m, "h": h, "saved": old.as_posix(), "same_rows": same, "r2_new": r2(p), "r2_saved": r2(q),
                             "max_gap": float(np.abs(p["mu"].to_numpy() - q["mu"].to_numpy()).max()) if same else np.nan,
                             "first_day": str(ctx.dates[p["pos"].min()].date()), "last_day": str(ctx.dates[p["pos"].max()].date()),
                             "n": len(p)})
            if m == "R1-sparse":
                reasons.append(off_reason(a, ca).reset_index().assign(inputs=name))
                t = ca[(ca["h"] == 120) & ca["y"].notna()]
                e2, b2 = (t["y"] - t["mu"]) ** 2, (t["y"] - t["m"]) ** 2
                t = t.assign(date=ctx.dates[t["pos"]], loss=e2 - b2, move=(t["mu"] - t["m"]).abs() > 1e-12, share=(e2 - b2) / b2.sum())
                days.append(t[t["move"]][["date", "fold", "y", "m", "mu", "lam_c", "loss", "share"]].assign(inputs=name))
    pd.set_option("display.width", 220, "display.max_columns", 40)
    for f, t in {"reproduction": pd.DataFrame(rows), "off_reason": pd.concat(reasons), "active_days_120": pd.concat(days)}.items():
        t.to_csv(OUT / f"{f}.csv", index=False)
        print((t.groupby(["inputs", "fold"])["share"].agg(["size", "sum", "min", "max"]) if f.startswith("active") else t).to_string())
    mf.write_json(OUT / "manifest.json", {"written_at": mf.utc_now(), "configs": {
        k: mf.sha256_lf(c) for k, (c, _) in SETS.items()}, "saved": {k: s.as_posix() for k, (_, s) in SETS.items()},
        "environment": mf.environment(), **mf.git_info()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
