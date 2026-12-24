"""Measured cost of one setting (RA-SPEC §11): parameters, peak memory, latency, preprocessing, refresh, failures.

    python -m src.tchin.ra.cost R1 R2-A --out experiments/ra_tchin [--fold 16]

Uses the setting that most horizons selected in that fold. Run it with nothing else on the GPU.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.tchin.ra import linear as ln
from src.tchin.ra import run as rr
from src.tchin.ra.features import TOKENS, Inputs


def timed(f, n: int, warmup: int = 10) -> np.ndarray:
    """Milliseconds per call, after warm-up, with the GPU synchronized on both sides."""
    out = []
    for i in range(n + warmup):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        if i >= warmup:
            out.append(1e3 * (time.perf_counter() - t))
    return np.array(out)


def latency(ens, data, batch: int, n: int = 200) -> dict:
    rows = np.arange(len(data.z) - batch, len(data.z))
    ms, failed = [], 0
    try:
        ms = timed(lambda: ens.predict(data, rows), n)
    except RuntimeError:
        failed = n
    q = np.percentile(ms, [50, 95, 99]) if len(ms) else [np.nan] * 3
    return {f"p{p}_ms_b{batch}": float(x) for p, x in zip((50, 95, 99), q, strict=True)} | {f"failed_b{batch}": failed}


def sdpa_profile(d: int, heads: int, t: int, p: int, batch: int = 32) -> dict:
    """Forward time of each attention kernel on the time axis and on the variable axis, outside vmap."""
    out = {}
    for axis, (b, n) in {"time": (batch * p, t), "variable": (batch * t, p)}.items():
        q = torch.randn(b, heads, n, d // heads, device="cuda")
        mask = torch.zeros(b, 1, 1, n, device="cuda")
        for k in (SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION):
            try:
                with sdpa_kernel(k):
                    f = lambda: torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=mask)  # noqa: B023, E731
                    out[f"sdpa_{axis}_{k.name.lower()}_ms"] = float(np.median(timed(f, 30)))
            except RuntimeError:
                out[f"sdpa_{axis}_{k.name.lower()}_ms"] = float("nan")  # the kernel refuses this mask or shape
    return out


def measure(name: str, out: Path, k: int) -> dict:
    cfg = rr.load_config()
    ctx = rr.context(cfg)
    fold, v = ctx.folds[k], rr.VARIANTS[name]
    inp, tasks = Inputs(ctx.frame, ctx.feature_columns, cfg["lookback"]), rr.real_tasks(ctx)
    log = rr.load_log(out, name, k)
    c = int(np.bincount(log["choice"]).argmax())
    steps = np.array(log["best_step"])[:, c].clip(min=1)
    lin = [ln.GRID[i] for i in rr.load_log(out, "R0", k)["choice"]]
    end = rr.bounds(fold, cfg)[2]
    days = () if v.encoder == "none" else tuple(d for d, _ in TOKENS[v.tokens])
    t0 = time.perf_counter()
    data = inp.stage(end, token_days=days)
    torch.cuda.synchronize()
    prep = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()
    seg = rr.segment(tasks, end, cfg)
    ens, info, _ = rr.fit_group(v, cfg["trials"][c], inp, data, seg, tasks, cfg, lin, steps=steps)
    row = {"model": name, "trial": c, "params_per_horizon": ens.n_params,
           "peak_train_memory_mb": torch.cuda.max_memory_allocated() / 2**20, "preprocess_s": prep,
           "refit_5_horizons_s": info["seconds"], "daily_refresh_s": prep + info["seconds"],
           "fold_wall_clock_s": log["seconds"], **latency(ens, data, 1), **latency(ens, data, 64)}
    if v.encoder != "none":
        t = cfg["trials"][c]
        row |= sdpa_profile(t["d"], t["heads"], sum(n for _, n in TOKENS[v.tokens]), inp.p)
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variants", nargs="+", choices=list(rr.VARIANTS))
    ap.add_argument("--out", type=Path, default=rr.OUT)
    ap.add_argument("--fold", type=int, default=16)
    a = ap.parse_args(argv)
    t = pd.DataFrame([measure(n, a.out, a.fold) for n in a.variants])
    t.to_csv(a.out / "cost.csv", index=False)
    print(t.round(2).T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
