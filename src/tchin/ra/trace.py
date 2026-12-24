"""Where does training lose a weak planted signal? Follows the kept signal and the learned noise step by step.

    python -m src.tchin.ra.trace --fold 16 --out experiments/ra_tchin_trace

Planted targets only (RA-SPEC §10.2); no real return is read as a target and nothing here selects a model.
With mu the correction and S the planted signal on held-out days: kept = cov(mu, S) / var(S), noise = the variance of
mu - kept * S over var(S), recovery = 1 - E(S - mu)^2 / E S^2 up to the means.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.tchin.ra import run as rr
from src.tchin.ra import training as tr
from src.tchin.ra.features import TOKENS
from src.tchin.ra.gated_main import GatedMainRATchin, noise_level
from src.tchin.ra.synthetic import JUDGED, make_tasks

# one change each, from the first trial of configs/ra_tchin.yaml (batch 32, lr 1e-3, dropout 0.1)
PARTS = {"linear": ("beta",), "main": ("main_lin", "main_quad", "main_out"), "pair": ("w",), "gated": ("main_ctx",)}
CASES: dict[str, dict] = {
    "base": {},
    "batch256": {"batch": 256},
    "full_batch": {"batch": 100_000},
    "lr_1e-4": {"lr": 1e-4},
    "no_dropout": {"dropout": 0.0},
    "static_gate": {"gate": "static"},
    "no_group_penalty": {"rho_e": 0.0, "rho_m": 0.0},
    "random_start": {"cold": True},
    "lr_3e-5": {"lr": 3e-5},
    "lr_1e-4_batch256": {"lr": 1e-4, "batch": 256},
    "lr_1e-4_full": {"lr": 1e-4, "batch": 100_000},
    "lr_1e-4_beta": {"lr": 1e-4, "rho_l": 0.1},
    # inside the ranges of the specification (lr 3e-4 to 1e-3, batch 16 to 64), with stronger group penalties
    "lr_3e-4": {"lr": 3e-4},
    "lr_3e-4_x3": {"lr": 3e-4, "rho_m": 0.12, "rho_e": 0.015},
    "lr_3e-4_x10": {"lr": 3e-4, "rho_m": 0.4, "rho_e": 0.05},
    "lr_3e-4_x10_b64": {"lr": 3e-4, "rho_m": 0.4, "rho_e": 0.05, "batch": 64},
    "lr_3e-4_x20_b64": {"lr": 3e-4, "rho_m": 0.8, "rho_e": 0.1, "batch": 64},
    "lr_3e-5_x3": {"lr": 3e-5, "rho_m": 0.12, "rho_e": 0.015},
}
# the structures of stage R2 with the same training setting; the encoder feeds the pair gate only (RA-PAPER figure 1)
FIXED = {"lr": 3e-4, "rho_m": 0.4, "rho_e": 0.05}
CASES |= {f"{v}_fixed": FIXED | {"variant": v} for v in ("R1", "R2-T", "R2-V", "R2-A")}
# comparison model outside the paper: R1 with market-dependent main effects; the value multiplies noise_level()
CASES |= {"R1_gated": FIXED | {"main_gate": 1.0}, "R1_gated_x2": FIXED | {"main_gate": 2.0}}
# added after the first run, in which the penalty kept every gated slope at zero: a diagnosis, not a tuned setting
CASES |= {f"R1_gated_x{m:g}": FIXED | {"main_gate": m} for m in (0.5, 0.25, 0.0)}


def measure(mu: np.ndarray, s: np.ndarray) -> dict[str, float]:
    m, c = mu - mu.mean(), s - s.mean()
    kept = float(m @ c / (c @ c))
    return {"kept": kept, "noise": float(((m - kept * c) ** 2).sum() / (c @ c)),
            "recovery": float(1 - ((s - mu) ** 2).sum() / (s ** 2).sum())}


def trace(name: str, change: dict, inp, tasks, truth, fold, cfg: dict, steps: int, every: int) -> pd.DataFrame:
    change = dict(change)
    cold, gated = change.pop("cold", False), change.pop("main_gate", None)
    v = replace(rr.VARIANTS[change.pop("variant", "R1")], **{k: change.pop(k) for k in ("gate",) if k in change})
    trial = cfg["trials"][0] | change
    a, s0, _, end = rr.bounds(fold, cfg)
    days = () if v.encoder == "none" else tuple(d for d, _ in TOKENS[v.tokens])
    seg, data = rr.segment(tasks, a, cfg), inp.stage(a, token_days=days)
    trial["batch"] = min(trial["batch"], min(len(r) for r in seg.rows))
    val, hold, rows = rr.validation(tasks, seg, s0), np.arange(a, end), []
    plain, begin, seen = tr.Ensemble.predict, tr.start, [0]

    def note(ens, step: int, params) -> None:
        lin, f = plain(ens, data, hold, params=params)
        alone = {}  # the noise each part brings when the others are switched off
        for part, own in PARTS.items():
            off = {n for q, names in PARTS.items() if q != part for n in names}
            pl, pf = plain(ens, data, hold, params={k: torch.zeros_like(x) if k in off else x for k, x in params.items()})
            alone[part] = pl[..., 0] + pf[..., 0]
        for i, t in enumerate(tasks):
            mu = (lin[i, :, 0] + f[i, :, 0]) * seg.s[i]
            s = truth[t.key][hold]
            got = measure(mu, s) if s.any() else {"kept": np.nan, "noise": float(mu.var()), "recovery": np.nan}
            rows.append({"case": name, "fold": fold.fold_id, "task": t.key, "step": step, **got} | {
                f"var_{q}": float((x[i] * seg.s[i]).var() / (s.var() if s.any() else 1)) for q, x in alone.items()})

    def predict(self, d, r, chunk=256, params=None):
        if params is not None:  # only the validation passes give parameters: steps 1, every, 2 * every, ...
            note(self, 1 if seen[0] == 0 else seen[0] * every, params)
            seen[0] += 1
        return plain(self, d, r, chunk, params)

    def warm(params, *args):
        if not cold:
            begin(params, *args)

    small = cfg | {"training": cfg["training"] | {"max_steps": steps, "eval_every": every, "patience": 10 ** 6}}
    net = tr.RATchin
    if gated is not None:
        small["training"]["rho_g"] = gated * noise_level(min(map(len, seg.rows)), inp.p, data.market.shape[1], trial["r"])
        tr.RATchin = GatedMainRATchin
    tr.Ensemble.predict, tr.start = predict, warm
    try:
        _, info, _ = rr.fit_group(v, trial, inp, data, seg, tasks, small, [], val=val)
    finally:
        tr.Ensemble.predict, tr.start, tr.RATchin = plain, begin, net
    out = pd.DataFrame(rows)
    best = dict(zip([t.key for t in tasks], info["best_step"], strict=True))
    return out.assign(best_step=out["task"].map(best), seconds=info["seconds"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, nargs="+", default=[16])
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    ap.add_argument("--rho", type=float, default=0.03)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--out", type=Path, default=Path("experiments/ra_tchin_trace"))
    a = ap.parse_args(argv)
    cfg = rr.load_config()
    ctx = rr.context(cfg)
    inp = rr.make_inputs(ctx, cfg)
    tasks, truth = make_tasks(inp, cfg)
    keep = {"null|0", *(f"{s}|{a.rho:g}" for s in JUDGED)}
    tasks = [t for t in tasks if t.key in keep]
    a.out.mkdir(parents=True, exist_ok=True)
    for k in a.fold:
        for c in a.cases:
            t0 = time.time()
            trace(c, CASES[c], inp, tasks, truth, ctx.folds[k], cfg, a.steps, a.every).to_csv(
                a.out / f"{c}_f{k:02d}.csv", index=False)
            print(f"fold {k} {c}: {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
