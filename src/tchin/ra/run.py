"""Staged RA-TCHIN experiments (RA-SPEC §10). Development folds only; dates in P are refused.

    python -m src.tchin.ra.run R0 R1-sparse                                   # 22 groups (default)
    python -m src.tchin.ra.run R0 R1 R2-A ... --config configs/ra_tchin.yaml   # 33 groups

Per fold, always past-only:
    A  fit [.., val)        -> selection and early stopping on the last 250 training days
    B  refit [.., search)   -> forecasts of the search segment, used only to estimate lambda
    C  refit [.., confirm)  -> forecasts of the confirm segment (the reported ones)
Finished (variant, fold) pairs are stored and skipped on a restart.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.tchin.ra import linear as ln
from src.tchin.ra.chin import ModelConfig
from src.tchin.ra.features import TOKENS, Inputs, StageData, anchor
from src.tchin.ra.shrinkage import eta_for, fit_joint, fit_shrinkage, fit_staged
from src.tchin.ra.warmstart import design, lasso_cv
from src.tchin.train.walk_forward import Fold, assert_pre_p

CONFIG = Path("configs/ra_tchin.yaml")          # evaluation rules, trials, the full 33 groups
DEFAULT = Path("configs/ra_tchin_g22.yaml")     # inputs of new runs (user decision 2026-12-24): 22 groups, no flows
OUT = Path("experiments/ra_tchin")
SYNTHETIC_FLAG = "synthetic_tasks"


@dataclass(frozen=True)
class Variant:
    name: str
    base: str | None = None   # None: tuned over the 10 trials; else reuse the setting that ``base`` selected
    encoder: str = "none"
    gate: str = "market"
    pairs: str = "domain"     # domain | oof | all (no screening)
    fit: str = "joint"        # joint | staged (linear fixed, CHIN on cross-fit residuals)
    loss: str = "mse"
    tokens: str = "patch5"
    shared: bool = False      # one model for all horizons
    alpha: float | None = None
    steps: int = 1
    tied: bool = True
    anchor: float = 0.0
    triple: bool = False
    solver: str = "adamw"     # adamw | lasso (user-approved: the same terms, static gate, no tanh layer)


AXIAL = {"encoder": "TV", "gate": "context"}
VARIANTS = {v.name: v for v in [
    Variant("R1"),
    Variant("R1-sparse", gate="static", solver="lasso"),
    Variant("R2-A", **AXIAL),
    Variant("R2-T", encoder="T", gate="context"),
    Variant("R2-V", encoder="V", gate="context"),
    Variant("R3-Tied2", steps=2, **AXIAL),
    Variant("R3-Tied3", steps=3, **AXIAL),
    Variant("R3-Untied2", steps=2, tied=False, **AXIAL),
    Variant("R3-Untied3", steps=3, tied=False, **AXIAL),
    # one-factor comparisons at the selected setting, no further search
    Variant("R1-static", "R1", gate="static"),
    Variant("R1-oofpairs", "R1", pairs="oof"),
    Variant("R1-allpairs", "R1", pairs="all"),
    Variant("R1-staged", "R1", fit="staged"),
    Variant("R1-huber", "R1", loss="huber"),
    Variant("R1-shared", "R1", shared=True),
    Variant("R2-A-daily", "R2-A", tokens="daily", **AXIAL),
    Variant("R2-A-recent", "R2-A", tokens="recent", **AXIAL),
    Variant("R2-A-alpha1", "R2-A", alpha=1.0, **AXIAL),
    Variant("R2-A-shared", "R2-A", shared=True, **AXIAL),
    Variant("R3-Tied2-g1", "R3-Tied2", steps=2, anchor=0.1, **AXIAL),
    Variant("R3-Tied2-g2", "R3-Tied2", steps=2, anchor=0.2, **AXIAL),
    Variant("R4-triple", "R1", triple=True),
]}


@dataclass
class Task:
    """One target series with its own label maturity."""

    key: str
    h: int
    y: np.ndarray


@dataclass
class Segment:
    """Rows, targets and scale of one fitting stage, per task."""

    end: int
    rows: list[np.ndarray]
    target: np.ndarray   # [E, n], (y - m) / s
    s: np.ndarray        # [E]
    level: np.ndarray    # [E] mean of all labels matured before ``end`` (the served m)

    def only(self, m: list[int]) -> Segment:
        return Segment(self.end, [self.rows[i] for i in m], self.target[m], self.s[m], self.level[m])


def load_config(path: Path = CONFIG) -> dict:
    """A file with ``base`` changes only the keys it names; the evaluation rules and trials cannot be among them."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if "base" not in cfg:
        return cfg
    base = load_config(Path(cfg.pop("base")))
    if set(cfg) - {"name", "snapshot", "price_snapshot", "series", "domain_pairs", "lookback", "train_days", "splits"}:
        raise ValueError(f"{path} may change the inputs and the training window only")
    return base | cfg


def default_out(config: Path) -> Path:
    """One result folder per input set, so results of different inputs are never mixed."""
    name = load_config(config).get("name")
    return OUT if name is None else OUT.with_name(f"{OUT.name}_{name}")


def make_inputs(ctx, cfg: dict, device: str = "cuda") -> Inputs:
    return Inputs(ctx.frame, ctx.feature_columns, cfg["lookback"], device, cfg.get("series"))


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def bounds(fold: Fold, cfg: dict) -> tuple[int, int, int, int]:
    s0 = len(fold.train)
    c0 = s0 + len(fold.search)
    return s0 - cfg["inner_validation_days"], s0, c0, c0 + len(fold.confirm)


def window_start(end: int, cfg: dict) -> int:
    """First day of the fitting rows that end before ``end``: 0 (expanding) or the last ``train_days`` days."""
    # REQ: SPEC-§8.1-01 (expanding/rolling)
    return max(0, end - cfg["train_days"]) if cfg.get("train_days") else 0


def segment(tasks: list[Task], end: int, cfg: dict) -> Segment:
    """Rows t with a full window, a known historical mean, and a label that ends before day ``end``."""
    # REQ: RA-SPEC-§3 (label_end), RA-SPEC-§4 (point-in-time m), RA-SPEC-§8.1 (robust scale from training rows)
    n, first = len(tasks[0].y), max(cfg["lookback"] - 1, window_start(end, cfg))
    target, rows, ss, level = np.full((len(tasks), n), np.nan), [], [], []
    for i, t in enumerate(tasks):
        d = t.y - anchor(t.y, t.h, cfg["min_anchor_labels"])
        r = np.arange(first, max(first, end - t.h))
        r = r[np.isfinite(d[r])]
        if len(r) < 200:
            raise ValueError(f"{t.key}: only {len(r)} usable training rows")
        s = 1.4826 * np.median(np.abs(d[r] - np.median(d[r])))
        target[i] = d / s
        ss.append(s)
        rows.append(r)
        level.append(np.nanmean(t.y[: end - t.h]))
    return Segment(end, rows, target, np.array(ss), np.array(level))


def validation(tasks: list[Task], seg: Segment, stop: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Validation rows [seg.end, stop) with matured labels; targets against the frozen level, as when serving."""
    y = np.stack([(t.y - m) / s for t, m, s in zip(tasks, seg.level, seg.s, strict=True)])
    rows = []
    for i, t in enumerate(tasks):
        r = np.arange(seg.end, stop - t.h)
        rows.append(r[np.isfinite(y[i, r])])
    return rows, y


def pair_table(v: Variant, budget: int, r: int, inp: Inputs, data: StageData, seg: Segment, tasks: list[Task],
               cfg: dict, lin: list[dict]) -> np.ndarray:
    """[E, n_pairs, 2]"""
    if v.pairs == "all":
        one = ln.all_pairs(inp.p)
    elif v.pairs == "domain":
        at = {g: i for i, g in enumerate(inp.layout.names)}
        one = np.array([[at[a], at[b]] for a, b in cfg["domain_pairs"][:budget]])
    else:
        z, u = data.z.double().cpu().numpy(), data.u[r].double().cpu().numpy()
        return np.stack([ln.screen_pairs(u, ln.crossfit_residual(z, seg.target[i], seg.rows[i], t.h, lin[i]),
                                         seg.rows[i], budget) for i, t in enumerate(tasks)])
    return np.stack([one] * len(tasks))


def fit_group(v: Variant, trial: dict, inp: Inputs, data: StageData, seg: Segment, tasks: list[Task], cfg: dict,
              lin: list[dict], val=None, steps=None):
    """Fit the given tasks with one setting. Returns (ensemble, info, linear betas of the staged fit or None)."""
    from src.tchin.ra.training import TrainConfig, fit

    target, val_target, betas = seg.target, None if val is None else val[1], None
    rows, vr = seg.rows, None if val is None else val[0]
    if v.fit == "staged":
        z = data.z.double().cpu().numpy()
        betas = [ln.fit_linear(z[r], target[i, r], c) for i, (r, c) in enumerate(zip(rows, lin, strict=True))]
        target = np.stack([ln.crossfit_residual(z, target[i], rows[i], t.h, lin[i]) for i, t in enumerate(tasks)])
        rows = [r[np.isfinite(target[i, r])] for i, r in enumerate(rows)]
        if val is not None:
            val_target = np.stack([val_target[i] - z @ b for i, b in enumerate(betas)])
    pairs = pair_table(v, trial["budget"], trial["r"], inp, data, seg, tasks, cfg, lin)
    mc = ModelConfig(p=inp.p, n_z=data.z.shape[1], n_market=data.market.shape[1], slots=inp.slots.shape[1],
                     n_out=len(tasks) if v.shared else 1, r=trial["r"], rank=trial["rank"], gate=v.gate,
                     linear=v.fit == "joint", encoder=v.encoder, d=trial["d"], heads=trial["heads"],
                     expansion=trial["expansion"], dropout=trial["dropout"], alpha=v.alpha or trial["alpha"],
                     steps=v.steps, tied=v.tied, anchor=v.anchor, patches=TOKENS[v.tokens])
    tc = TrainConfig(lr=trial["lr"], batch=trial["batch"], rho2=trial["rho2"], rho_l=trial["rho_l"],
                     rho_e=trial["rho_e"], rho_m=trial["rho_m"], loss=v.loss, seed=cfg["seed"], **cfg["training"])

    def together(a: np.ndarray, rs: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
        """All horizons as outputs of one member; labels outside a horizon's own rows are masked."""
        full = np.full_like(a, np.nan)
        for i, r in enumerate(rs):
            full[i, r] = a[i, r]
        return full.T[None], [np.unique(np.concatenate(rs))]

    if v.shared:
        target, rows = together(target, rows)
        pairs = pairs[:1]
        if val is not None:
            val_target, vr = together(val_target, vr)
        steps = None if steps is None else np.asarray(steps[:1])
    else:
        target = target[:, :, None]
        val_target = None if val is None else val_target[:, :, None]
    triples = None
    if v.triple:
        at = {g: i for i, g in enumerate(inp.layout.names)}
        triples = np.stack([np.array([[at[g] for g in t] for t in cfg["triples"]])] * len(pairs))
    ens, info = fit(mc, tc, data, target, rows, pairs, vr, val_target, steps, triples, device=inp.device,
                    warm=[max(t.h for t in tasks)] * len(pairs) if v.shared else [t.h for t in tasks])
    if v.shared:
        info["best_step"] = np.repeat(info["best_step"], len(tasks))
        info["val_mse"] = np.repeat(info["val_mse"], len(tasks))
    return ens, info, betas


def predict_group(v: Variant, ens, steps, betas, data: StageData, rows: np.ndarray):
    """(l, f) [E, rows] in units of s. A member whose best step is 0 makes no correction."""
    lin, f = ens.predict(data, rows)
    lin, f = (a[0].T if v.shared else a[..., 0] for a in (lin, f))
    zero = (np.asarray(steps) == 0)[:, None]
    lin, f = np.where(zero, 0.0, lin), np.where(zero, 0.0, f)
    if betas is not None:
        z = data.z.double().cpu().numpy()[rows]
        lin = np.stack([z @ b for b in betas])
    return lin, f


def split_tasks(v: Variant, choice: np.ndarray) -> list[tuple[int, list[int]]]:
    """Members that share a setting are trained together. Daily tokens go one by one (12 GB of memory)."""
    out = []
    for c in np.unique(choice):
        m = np.flatnonzero(choice == c).tolist()
        out += [(int(c), [i]) for i in m] if v.tokens == "daily" else [(int(c), m)]
    return out


def rows_frame(tasks, fold_id, seg: Segment, name: str, rows, lin, f, choice, steps) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({
        "task": t.key, "h": t.h, "fold": fold_id, "segment": name, "pos": rows, "y": t.y[rows], "m": seg.level[i],
        "linear": lin[i] * seg.s[i], "chin": f[i] * seg.s[i], "s": seg.s[i], "trial": int(choice[i]),
        "best_step": int(steps[i])}) for i, t in enumerate(tasks)], ignore_index=True)


def run_linear(inp: Inputs, tasks: list[Task], fold: Fold, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """R0: historical mean + linear skip."""
    a, s0, c0, e = bounds(fold, cfg)
    t0, frames = time.perf_counter(), []
    seg, z = segment(tasks, a, cfg), inp.stage(a, rs=(4,), fit_start=window_start(a, cfg)).z.double().cpu().numpy()
    vr, vt = validation(tasks, seg, s0)
    score = np.array([[np.mean((vt[i, vr[i]] - z[vr[i]] @ ln.fit_linear(z[r], seg.target[i, r], g)) ** 2)
                       for g in ln.GRID] for i, r in enumerate(seg.rows)])
    choice = score.argmin(1)
    for end, stop, name in ((s0, c0, "cal"), (c0, e, "test")):
        seg, z = segment(tasks, end, cfg), inp.stage(end, rs=(4,), fit_start=window_start(end, cfg)).z.double().cpu().numpy()
        rows = np.arange(end, stop)
        lin = np.stack([z[rows] @ ln.fit_linear(z[r], seg.target[i, r], ln.GRID[choice[i]])
                        for i, r in enumerate(seg.rows)])
        frames.append(rows_frame(tasks, fold.fold_id, seg, name, rows, lin, np.zeros_like(lin), choice,
                                 np.zeros(len(tasks))))
    return pd.concat(frames), {"val_mse": score.tolist(), "choice": choice.tolist(),
                               "seconds": time.perf_counter() - t0}


def run_sparse(v: Variant, inp: Inputs, tasks: list[Task], fold: Fold, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """R1-sparse: mean + linear + mains + pairs, solved by a lasso on realized returns of the training rows."""
    # REQ: RA-SPEC-§8.1-02 (approved change, DEVIATIONS.md)
    a, s0, c0, e = bounds(fold, cfg)
    t0, frames, n = time.perf_counter(), [], len(tasks)
    # the distinct (lag basis, pair budget) settings of the common trial list; alpha is chosen inside the training rows, past to future
    grid = list(dict.fromkeys((t["r"], t["budget"]) for t in cfg["trials"]))

    @lru_cache(maxsize=32)
    def inner_stage(fit_start: int, cutoff: int) -> StageData:
        return inp.stage(cutoff, fit_start=fit_start)

    def solve(seg: Segment, data: StageData, i: int, g: tuple[int, int], rows: np.ndarray):
        pairs = torch.as_tensor(pair_table(v, g[1], g[0], inp, data, seg, tasks[i:i + 1], cfg, [])[0],
                                device=inp.device)
        x, r = design(data.z, data.u[g[0]], pairs), seg.rows[i]
        y = torch.as_tensor(seg.target[i, r], dtype=x.dtype, device=x.device)
        def inner_features(cutoff: int) -> tuple[torch.Tensor, torch.Tensor]:
            inner = inner_stage(window_start(seg.end, cfg), cutoff)
            return inner.z[r], inner.u[g[0]][r]

        b = lasso_cv(data.z[r], data.u[g[0]][r], pairs, y, r, tasks[i].h, inner_features=inner_features)
        nz = data.z.shape[1]
        lin = x[rows, :nz] @ b[:nz]
        f = (x[rows, nz:] - x[r, nz:].mean(0)) @ b[nz:]  # b_h centers the products: no terms, no correction
        k = [nz, inp.p * g[0], inp.p * g[0] * (g[0] + 1) // 2, len(pairs) * g[0] ** 2]
        return lin.double().cpu().numpy(), f.double().cpu().numpy(), [int((q != 0).sum()) for q in b.split(k)]

    seg, data = segment(tasks, a, cfg), inp.stage(a, fit_start=window_start(a, cfg))
    vr, vt = validation(tasks, seg, s0)
    score = np.array([[np.mean((vt[i, vr[i]] - sum(solve(seg, data, i, g, vr[i])[:2])) ** 2) for g in grid]
                      for i in range(n)])
    choice, terms = score.argmin(1), {}
    for end, stop, name in ((s0, c0, "cal"), (c0, e, "test")):
        seg, data, rows = segment(tasks, end, cfg), inp.stage(end, fit_start=window_start(end, cfg)), np.arange(end, stop)
        got = [solve(seg, data, i, grid[choice[i]], rows) for i in range(n)]
        terms[name] = [g[2] for g in got]  # non-zero coefficients: linear, main, lag x lag, pair
        frames.append(rows_frame(tasks, fold.fold_id, seg, name, rows, [g[0] for g in got], [g[1] for g in got],
                                 choice, np.zeros(n)))
    return pd.concat(frames), {"val_mse": score.tolist(), "choice": choice.tolist(), "grid": grid, "terms": terms,
                               "seconds": time.perf_counter() - t0}


def run_fold(v: Variant, inp: Inputs, tasks: list[Task], fold: Fold, cfg: dict, lin_choice: list[int],
             base_choice: list[int] | None = None) -> tuple[pd.DataFrame, dict]:
    a, s0, c0, e = bounds(fold, cfg)
    t0, frames = time.perf_counter(), []
    lin = [ln.GRID[c] for c in lin_choice]
    days = () if v.encoder == "none" else tuple(d for d, _ in TOKENS[v.tokens])
    trials, n = cfg["trials"], len(tasks)
    seg, data = segment(tasks, a, cfg), inp.stage(a, token_days=days)
    vr, vt = validation(tasks, seg, s0)
    score, best = np.full((n, len(trials)), np.nan), np.zeros((n, len(trials)), dtype=int)
    if v.shared and base_choice is not None:  # one setting for the shared model: the one most horizons chose
        base_choice = [int(np.bincount(base_choice).argmax())] * n
    todo = ([(c, list(range(n))) for c in range(len(trials))] if base_choice is None
            else split_tasks(v, np.asarray(base_choice)))
    for c, m in todo:
        _, info, _ = fit_group(v, trials[c], inp, data, seg.only(m), [tasks[i] for i in m], cfg,
                               [lin[i] for i in m], val=([vr[i] for i in m], vt[m]))
        score[m, c], best[m, c] = info["val_mse"], info["best_step"]
    choice = np.nanargmin(score, axis=1)
    steps = best[np.arange(n), choice]
    fits = []
    for end, stop, name in ((s0, c0, "cal"), (c0, e, "test")):
        seg, data = segment(tasks, end, cfg), inp.stage(end, token_days=days)
        rows = np.arange(end, stop)
        ls, fs = np.zeros((n, len(rows))), np.zeros((n, len(rows)))
        for c, m in split_tasks(v, choice):
            ens, info, betas = fit_group(v, trials[c], inp, data, seg.only(m), [tasks[i] for i in m], cfg,
                                         [lin[i] for i in m], steps=steps[m])
            ls[m], fs[m] = predict_group(v, ens, steps[m], betas, data, rows)
            fits.append({"segment": name, "trial": c, "tasks": m, "seconds": info["seconds"],
                         "n_params": ens.n_params})
        frames.append(rows_frame(tasks, fold.fold_id, seg, name, rows, ls, fs, choice, steps))
    return pd.concat(frames), {"val_mse": score.tolist(), "best_step": best.tolist(), "choice": choice.tolist(),
                               "fits": fits, "seconds": time.perf_counter() - t0}


# ------------------------------------------------------------------ calibration


def calibrate(raw: pd.DataFrame, starts: dict[int, int]) -> pd.DataFrame:
    """Test rows with lambda from the calibration rows of this and earlier folds, matured before the test start."""
    # REQ: RA-SPEC-§4.1 (past OOF only), RA-SPEC-§10.3
    out = []
    for (_, h), g in raw.groupby(["task", "h"], sort=False):
        cal, test = g[g["segment"] == "cal"], g[g["segment"] == "test"]
        for k, t in test.groupby("fold"):
            c = cal[(cal["fold"] <= k) & (cal["pos"] + h < starts[k]) & cal["y"].notna()]
            e = (c["y"] - c["m"]).to_numpy(float)
            a, b = c["linear"].to_numpy(float), c["chin"].to_numpy(float)
            eta = (eta_for(a, h), eta_for(b, h))
            lam, lam0, lams = fit_joint(e, a, b, *eta), fit_joint(e, a, b), fit_staged(e, a, b, *eta)
            tl, tc = t["linear"], t["chin"]
            out.append(t.assign(lam_l=lam[0], lam_c=lam[1], n_cal=len(c), mu_raw=t["m"] + tl + tc,
                                mu=t["m"] + lam[0] * tl + lam[1] * tc,
                                mu_eta0=t["m"] + lam0[0] * tl + lam0[1] * tc,
                                mu_staged=t["m"] + lams[0] * tl + lams[1] * tc))
    return pd.concat(out, ignore_index=True)


def shrink_saved(pred: pd.DataFrame, bench: pd.DataFrame, starts: dict[int, int], pos: dict) -> pd.DataFrame:
    """D0: saved forecasts of an existing model, shrunk toward the mean; lambda from earlier folds only."""
    key = ["horizon", "fold", "date"]
    d = pred.merge(bench[[*key, "loc"]].rename(columns={"loc": "m"}), on=key, validate="one_to_one")
    d["pos"] = d["date"].map(pos)
    out = []
    for h, g in d.groupby("horizon"):
        for k, t in g.groupby("fold"):
            c = g[(g["fold"] < k) & (g["pos"] + h < starts[k])]
            corr = (c["loc"] - c["m"]).to_numpy(float)
            lam = fit_shrinkage((c["y"] - c["m"]).to_numpy(float), corr, eta_for(corr, h)) if len(c) else 0.0
            out.append(pd.DataFrame({
                "task": f"h{h}", "h": h, "fold": k, "segment": "test", "pos": t["pos"], "y": t["y"], "m": t["m"],
                "linear": 0.0, "chin": t["loc"] - t["m"], "s": np.nan, "trial": -1, "best_step": -1, "lam_l": 0.0,
                "lam_c": lam, "n_cal": len(c), "mu_raw": t["loc"], "mu": t["m"] + lam * (t["loc"] - t["m"])}))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ runner


def context(cfg: dict):
    from src.tchin.train.run_p0 import prepare_context

    # "splits" names another limit; only configs/ra_tchin_g*_view.yaml do (user decision 2026-12-28, configs/p_view.yaml)
    ctx = prepare_context(snapshot=cfg["snapshot"], batch=1, models=["hist_mean"], splits_path=cfg.get("splits", "configs/splits.yaml"))
    assert_pre_p(ctx.dates, ctx.cfg)  # REQ: RA-SPEC-§10.3 — the locked period stays locked
    return ctx


def real_tasks(ctx) -> list[Task]:
    return [Task(f"h{h}", h, ctx.frame[f"y_h{h}"].to_numpy(float)) for h in ctx.horizons]


def paths(out: Path, name: str, k: int) -> tuple[Path, Path]:
    d = Path(out) / "artifacts" / "folds"
    return d / f"{name}_f{k:02d}.parquet", d / f"{name}_f{k:02d}.json"


def load_log(out: Path, name: str, k: int) -> dict:
    return json.loads(paths(out, name, k)[1].read_text(encoding="utf-8"))


def collect(out: Path, name: str, folds: list[int]) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(paths(out, name, k)[0]) for k in folds], ignore_index=True)


_STATE: dict = {}


def _job(args: tuple[str, int, str, str]) -> str:
    name, k, out = args[0], args[1], Path(args[2])
    pq, js = paths(out, name, k)
    if js.exists():
        return f"{name} fold {k}: already done"
    if not _STATE:
        cfg = load_config(Path(args[3]))
        ctx = context(cfg)
        inp = make_inputs(ctx, cfg)
        if (out / "artifacts" / SYNTHETIC_FLAG).exists():  # planted targets instead of realized returns
            from src.tchin.ra.synthetic import make_tasks

            tasks = make_tasks(inp, cfg)[0]
        else:
            tasks = real_tasks(ctx)
        _STATE.update(cfg=cfg, ctx=ctx, inp=inp, tasks=tasks)
    cfg, inp, tasks, fold = _STATE["cfg"], _STATE["inp"], _STATE["tasks"], _STATE["ctx"].folds[k]
    if (cfg.get("series") or cfg.get("train_days") or cfg["lookback"] != 120) and name != "R0" and VARIANTS[name].solver != "lasso":
        raise ValueError("reduced inputs and other windows are supported by R0 and the lasso variant only")
    if name == "R0":
        df, log = run_linear(inp, tasks, fold, cfg)
    elif VARIANTS[name].solver == "lasso":
        df, log = run_sparse(VARIANTS[name], inp, tasks, fold, cfg)
    else:
        v = VARIANTS[name]
        base = None if v.base is None else load_log(out, v.base, k)["choice"]
        df, log = run_fold(v, inp, tasks, fold, cfg, load_log(out, "R0", k)["choice"], base)
    df.to_parquet(pq, index=False)
    js.write_text(json.dumps(log | {"variant": name, "fold": k, "config_hash": config_hash(cfg)}), encoding="utf-8")
    return f"{name} fold {k}: {log['seconds']:.0f}s"


def run(names: list[str], out: Path, folds: list[int], jobs: int, config: Path = CONFIG) -> None:
    from concurrent.futures import ProcessPoolExecutor

    pool = ProcessPoolExecutor(jobs) if jobs > 1 else None
    try:
        for name in names:
            work, t0 = [(name, k, str(out), str(config)) for k in folds], time.time()
            for msg in (pool.map(_job, work) if pool else map(_job, work)):
                print(msg, flush=True)
            print(f"== {name}: {time.time() - t0:.0f}s", flush=True)
    finally:
        if pool:
            pool.shutdown()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variants", nargs="+", choices=["R0", *VARIANTS])
    ap.add_argument("--out", type=Path, help="default: the folder of the config")
    ap.add_argument("--config", type=Path, default=DEFAULT)
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--synthetic", action="store_true", help="planted targets instead of realized returns")
    a = ap.parse_args(argv)
    a.out = a.out or default_out(a.config)
    folds = a.folds if a.folds is not None else (load_config(a.config)["synthetic"]["folds"] if a.synthetic
                                                 else list(range(17)))
    (a.out / "artifacts" / "folds").mkdir(parents=True, exist_ok=True)
    flag = a.out / "artifacts" / SYNTHETIC_FLAG
    if a.synthetic:
        flag.touch()
    elif flag.exists():
        raise ValueError(f"{a.out} holds synthetic results")
    run(a.variants, a.out, folds, a.jobs, a.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
