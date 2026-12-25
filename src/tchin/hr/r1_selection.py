"""D1 / D2 for the paper-style R1 (33 groups, AdamW): one fixed setting, the original last-year choice and robust rules.

    python -m src.tchin.hr.r1_selection

All rules read the same fits, so they share dates, seed, targets, inputs and training budget. Each of the ten trials is
fitted once per block with early stopping on the last 250 training days. The linear skip and CHIN share one lambda.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.hr import synthetic as sy
from src.tchin.hr.core import METHODS, Series, Setting, block_level, serve, starts
from src.tchin.hr.features import Designs
from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf

R1_CONFIG = Path("configs/ra_tchin_v4.yaml")
OUT = Path("experiments/hr_chin_r1_selection")


def main() -> int:
    start = time.perf_counter()
    cfg, rc, g22 = rr.load_config(sy.CONFIG), rr.load_config(R1_CONFIG), rr.load_config(rr.DEFAULT)
    ctx = rr.context(rc)
    sr, truth = sy.make_series(Designs(rr.make_inputs(ctx, g22, "cpu"), cfg), cfg)
    s = cfg["synthetic"]
    keep = [i for i, k in enumerate(sr.keys) if k == "null|0|iid" or (
        k.endswith(f"|{s['gate_rho']:g}|iid") and k.split("|")[0] in (*s["judged"], "incremental"))]
    sr = Series(1, [sr.keys[i] for i in keep], sr.y[keep])
    tasks = [rr.Task(k, 1, y) for k, y in zip(sr.keys, sr.y, strict=True)]
    inp, v, trials = rr.make_inputs(ctx, rc), rr.VARIANTS["R1"], rc["trials"]
    vs, n = starts(cfg, sr.y.shape[1]), sr.y.shape[1]
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
    # cached blocks belong to one set of targets and one training config
    key = hashlib.sha256(np.nan_to_num(sr.y).tobytes() + rr.config_hash(rc).encode()).hexdigest()
    mark = OUT / "artifacts" / "key.txt"
    if mark.exists() and mark.read_text() != key:
        raise ValueError(f"{OUT}/artifacts holds fits of other targets or settings")
    seconds: dict[str, float] = {}
    D = np.full((len(trials), len(tasks), n), np.nan)
    for b in vs[1:]:
        f, t0 = OUT / "artifacts" / f"block_{b}.npy", time.time()
        out = np.arange(b, min(b + cfg["grid"]["step"], n))
        if not f.exists():
            seg, data = rr.segment(tasks, b - 250, rc | {"min_anchor_labels": 100}), inp.stage(b - 250)
            vr, vt = rr.validation(tasks, seg, b)
            got = []
            for tr in trials:
                ens, info, _ = rr.fit_group(v, tr, inp, data, seg, tasks, rc, [], val=(vr, vt))
                lin, c = rr.predict_group(v, ens, info["best_step"], None, data, out)
                got.append((lin + c) * seg.s[:, None])
            np.save(f, np.stack(got))
            seconds[str(b)] = time.time() - t0
            print(b, f"{time.time() - t0:.0f}s", flush=True)
        D[:, :, out] = np.load(f)
    mark.write_text(key)
    times = OUT / "artifacts" / "fit_seconds.json"
    seconds = (json.loads(times.read_text()) if times.exists() else {}) | seconds
    times.write_text(json.dumps(seconds))
    level = block_level(sr.y, 1, cfg)
    ss = [Setting("r1", "adamw", t["rho_m"], size=(t["r"], t["rank"], t["budget"], -t["rho_m"])) for t in trials]
    rows = []
    for m in METHODS:
        st = serve("R1", sr, level, level, D, D, ss, 0, cfg, m)
        for w, k in (("five", s["windows"]), ("all17", list(range(17)))):
            rows += [r | {"method": m, "windows": w} for r in sy.score(
                "R1", sr, truth, level, st.served, st.base + np.nan_to_num(st.d), st.base, k, cfg, st.lam)]
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "recovery.csv", index=False)
    j = sy.judge(t, cfg)
    j.to_csv(OUT / "judgement.csv", index=False)
    print(j.round(4).to_string())
    sy.write_manifest(OUT, cfg, ctx, start, {
        "r1_config_sha256": mf.sha256_lf(R1_CONFIG), "groups": inp.p, "trials": trials, "series": sr.keys, "targets_key": key,
        "fit_seconds_per_block": seconds, "fit_seconds": sum(seconds.values())})
    return 0


if __name__ == "__main__":
    sys.exit(main())
