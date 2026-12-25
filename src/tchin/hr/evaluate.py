"""HR-CHIN on realized returns of the development windows (HR-SPEC §10, §11).

    python -m src.tchin.hr.evaluate

Comparison models are read from their saved results and are not refit (user instruction 2026-12-25).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.tchin.evaluation import backtest
from src.tchin.evaluation.bootstrap import block_bootstrap_ci, block_len_sensitivity, hac_mean_test
from src.tchin.hr import audit
from src.tchin.hr import single as sg
from src.tchin.hr.core import METHODS, Series, decay_weights, starts, train_rows
from src.tchin.hr.features import LINEAR_ROLES, Designs, purify
from src.tchin.hr.synthetic import neural_summary
from src.tchin.ra import evaluate as rae
from src.tchin.ra import run as rr
from src.tchin.ra.serving import Registry
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/hr_chin.yaml"), Path("experiments/hr_chin_real")
SAVED = Path("experiments/ra_tchin_g22")
# R1-sparse after its inner preprocessing was limited to past days; the file in SAVED is from before that correction
SAVED_R1 = Path("experiments/ra_tchin_codex_inner_preprocessing/real/predictions.parquet")
CORE = ["H0", "H1", "H2", "H2-enet", "H2-glasso", "H3"]
ON_R0 = {"R0+H1": ("H1", "R0-locked"), "R0+H1-nn": ("H1-nn", "R0-locked"), "R0+H2": ("H2", "R0-locked"),
         "R0+H2-hered": ("H2-hered", "R0-locked"), "R0+H2-enet": ("H2-enet", "R0-locked"), "R0+H2-glasso": ("H2-glasso", "R0-locked"), "R0+H1+H3": ("H3", "R0+H1")}
SHOWN = ["H0", "H1", "H2", "H3", "R0+H1", "R0+H2", "R0+H1+H3"]  # perturbation of every chain with the primary solver
HELD = ["H4", "H4-basis", "H4-rank", "H5", "H5-gate"]  # fitted on real data only when the expansion rule of the config holds


def role(h: int, cfg: dict) -> str:
    return next(k for k, v in cfg["roles"].items() if h in v)


def saved_forecasts(ctx) -> pd.DataFrame:
    """Saved comparison models, never refit; R1-sparse in its corrected version."""
    # REQ: HR-SPEC-§12 (120-day R1-sparse: +2.27% before, -2.03% after the correction)
    old, _ = rae.forecasts(SAVED, ctx)
    new = pd.read_parquet(SAVED_R1).assign(pos=lambda d: ctx.dates.get_indexer(pd.DatetimeIndex(d["origin"])))
    new = new.set_index(["horizon", "pos"])[["y_true", "m_hist", "mu_calibrated", "mu_raw"]]
    at = old["model"] == "R1-sparse"
    q = new.reindex(pd.MultiIndex.from_frame(old.loc[at, ["h", "pos"]]))
    if at.sum() != len(new) or not np.allclose(q["y_true"], old.loc[at, "y"]) or not np.allclose(q["m_hist"], old.loc[at, "m"]):
        raise ValueError("the corrected R1-sparse has other test rows")
    old.loc[at, "mu"], old.loc[at, "mu_raw"] = q["mu_calibrated"].to_numpy(), q["mu_raw"].to_numpy()
    return old


def locked_r0(ctx, inp, rc: dict, cfg: dict, shift: str | None = None) -> dict[int, np.ndarray]:
    """{h: [1, n]} forecasts of the earlier R0 pipeline, unchanged, also for the blocks before the first outer window.

    The later stages need past out-of-fold residuals of R0. Blocks whose first fit has too few labels stay NaN and are
    not used (warm-up).
    """
    # REQ: HR-SPEC-§4.1 (the verified R0 is a finished full prediction that is not modified), HR-SPEC-§10 H0
    n, first, step = len(ctx.dates), cfg["grid"]["first_test"], cfg["grid"]["step"]
    out = {}
    for task in rr.real_tasks(ctx):
        served = np.full((1, n), np.nan)
        for family in ([v for v in starts(cfg, n) if v < first], [v for v in starts(cfg, n) if v >= first]):
            raw, begin = [], {}
            for v in family:  # the outer windows keep their own calibration history, as in the saved run
                if v - 500 < cfg["grid"]["first_block"]:
                    continue
                fold = SimpleNamespace(fold_id=v, train=range(v - 500 + rc["inner_validation_days"]), search=range(250),
                                       confirm=range(min(step, n - v)))
                try:
                    use = inp if shift is None else audit.ShiftedInputs(inp, shift, v, audit.SHIFT)
                    raw.append(rr.run_linear(use, [task], fold, rc)[0])
                    begin[v] = v
                except ValueError:  # fewer than 200 usable training rows
                    continue
            if raw:
                t = rr.calibrate(pd.concat(raw, ignore_index=True), begin)
                served[0, t["pos"].to_numpy()] = t["mu"].to_numpy()
        out[task.h] = served
    return out


def fit(ctx, ds: Designs, cfg: dict, names: list[str], r0: dict) -> dict:
    """{(h, label): (stage, lower label)}; the primary chain, the pair-only control, selection controls and W0."""
    out = {}
    primary = cfg["selection"]["primary"]
    for h in ctx.horizons:
        sr = Series(h, ["real"], ctx.frame[f"y_h{h}"].to_numpy(float)[None])
        for method in METHODS:
            tag = "" if method == primary else f"|{method}"
            for name in names if not tag else [n for n in names if n in CORE]:
                low = sg.BASE[name]
                st, _, level = sg.run_stage(name, sr, out[h, low + tag][0] if low else None, ds, cfg, method)
                out[h, name + tag] = (st, low + tag if low else None)
        # REQ: HR-SPEC-§10 H2 (interaction only)
        out[h, "pair-only"] = (sg.run_stage("H2", sr, None, ds, cfg, label="pair-only")[0], None)
        for decay in cfg["decay"]:  # REQ: HR-SPEC-§8 (W0)
            if decay != "uniform":
                a, _, _ = sg.run_stage("H0", sr, None, ds, cfg, decay=decay)
                out[h, f"H0|{decay}"] = (a, None)
                out[h, f"H2|{decay}"] = (sg.run_stage("H2", sr, a, ds, cfg, decay=decay)[0], f"H0|{decay}")
        # REQ: HR-SPEC-§4.2 (warm-up): the same stages without the days on which H0 had no calibration history yet
        h0 = out[h, "H0"][0]
        late = replace(h0, served=np.where(np.arange(sr.y.shape[1]) >= h0.extra["first_calibrated"][0], h0.served, np.nan))
        for name in ("H1", "H2"):
            out[h, f"{name}|warmup"] = (sg.run_stage(name, sr, late, ds, cfg, label=f"{name}|warmup")[0], "H0")
        a = sg.run_stage("H0", sr, None, ds, cfg, loss="huber")[0]  # REQ: HR-SPEC-§4.2 (auxiliary loss)
        out[h, "H0|huber"] = (a, None)
        out[h, "H2|huber"] = (sg.run_stage("H2", sr, a, ds, cfg, loss="huber")[0], "H0|huber")
        out[h, "R0-locked"] = (SimpleNamespace(served=r0[h]), None)
        for label, (name, low) in ON_R0.items():
            out[h, label] = (sg.run_stage(name, sr, out[h, low][0], ds, cfg, label=label)[0], low)
        out[h, "level"] = (level, None)
        print("h", h, "fitted", flush=True)
    return out


def added(y, lower, mu, d, h: int) -> dict:
    """The stage against the stage below it on the same days."""
    # REQ: HR-SPEC-§11.1 (R2_add, paired loss differential, Clark-West as auxiliary), HR-SPEC-§4.3
    e, diff = y - lower, (y - mu) ** 2 - (y - lower) ** 2
    out = {"r2_add": float(-diff.sum() / (e ** 2).sum()), "active": float(np.mean(np.abs(mu - lower) > 1e-12)),
           "var_d": float(np.var(d)), "e_d": float(np.mean(e * d)), "corr_e_d": float(np.corrcoef(e, d)[0, 1]) if d.std() > 0 else np.nan,
           "slope_e_d": float(e @ d / (d @ d)) if d @ d > 0 else np.nan}
    if not np.allclose(diff, 0):
        lo, hi = block_bootstrap_ci(diff, max(5, h))
        base = (e ** 2).mean()
        out |= {"add_lo": -hi / base, "add_hi": -lo / base, "add_p_hac": hac_mean_test(diff, h=h)["p_value"],
                "add_p_cw": rae.clark_west(y, lower, mu, h),
                "add_block_sensitivity": "; ".join(f"{k}: [{-b / base:.4f}, {-a / base:.4f}]" for k, (a, b) in
                                                   block_len_sensitivity(diff, (max(5, h), 2 * max(5, h), 250)).items())}
    return out


def ledger(name: str, st, sr: Series, ds: Designs, cfg: dict) -> tuple[pd.DataFrame, float]:
    """Terms of one closed-form stage per test block and the largest gap between their sum and the served change."""
    # REQ: HR-SPEC-§5.4 (completeness, purification beside the raw terms, stability, perturbation)
    target = sg.linear_target(sr, cfg) if name == "H0" else sr.y - st.base
    rows, gap, n = [], 0.0, sr.y.shape[1]
    for k, v in enumerate(starts(cfg, n)):
        if v < cfg["grid"]["first_test"] or st.choice[0, k] < 0:
            continue
        out = np.arange(v, min(v + cfg["grid"]["step"], n))
        s, lam = st.extra["settings"][st.choice[0, k]], st.lam[0, k]
        terms, names = sg.coefficients(name, s, sr, 0, target, ds, v, cfg, out)
        gap = max(gap, float(np.abs(st.base[0, out] + lam * terms.sum(1) - st.served[0, out]).max()))
        u = ds.stage(v)[1][:, :, ds.rep]
        for j, c in enumerate(names):
            row = {"stage": name, "h": sr.h, "block": v, "term": c, "lam": lam, "mean_abs": np.abs(terms[:, j]).mean(),
                   "sum_abs_share": np.abs(terms[:, j]).sum() / max(np.abs(terms).sum(), 1e-300)}
            if s.design.startswith("pair") and j < len(ds.pairs) and "*" in c:
                a, b = ds.pairs[j]
                x = ds.get(s.design, v)[0][:, j]
                fitrows = np.arange(ds.inp.lookback - 1, v - sr.h)
                p = purify(x, u[:, a], u[:, b], fitrows)
                sd = x[fitrows].std()
                beta = np.polyfit(x[out], terms[:, j], 1)[0] if x[out].std() > 0 else 0.0
                row |= {"beta": beta * sd, "purified_share": float(p[out].var() / max(x[out].var(), 1e-300)),
                        "shift_01sd_first": float(np.abs(0.1 * beta * u[out, b]).mean()),
                        "shift_01sd_second": float(np.abs(0.1 * beta * u[out, a]).mean())}
            rows.append(row)
    return pd.DataFrame(rows), gap


def split_periods(long: pd.DataFrame, ds: Designs) -> pd.DataFrame:
    """R2 of the first 8 and the last 9 windows and of calm and tense origins (VIX against its own past-year median)."""
    # REQ: HR-SPEC-§11.1 (separate regimes as robustness), HR-SPEC-§1.3
    tense = np.nan_to_num(ds.regime_raw[:, 0]) > 0
    sets = {"r2_first8": long["fold"] < 8, "r2_last9": long["fold"] >= 8, "r2_calm": ~tense[long["pos"]], "r2_tense": tense[long["pos"]]}
    q = long.assign(e=(long["y"] - long["mu"]) ** 2, b=(long["y"] - long["m"]) ** 2)
    out = {}
    for k, keep in sets.items():
        g = q[keep].groupby(["model", "h"])[["e", "b"]].sum()
        out[k] = 1 - g["e"] / g["b"]
    return pd.DataFrame(out).reset_index()


def peak_memory_mb() -> float | None:
    """Largest working set of this process (Windows only)."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD), *((f"s{i}", ctypes.c_size_t) for i in range(8))]

    c = Counters(cb=ctypes.sizeof(Counters))
    get = ctypes.windll.kernel32.K32GetProcessMemoryInfo
    get.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    return c.s0 / 2 ** 20 if get(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb) else None


def resources(res: dict, ds: Designs, cfg: dict) -> pd.DataFrame:
    """Fit time, time of one refresh (all trials refit on the last block), chosen size and blocks that could not be fitted."""
    # REQ: HR-SPEC-§11.2
    rows = []
    for (h, name), (st, _) in res.items():
        if name in ("level", "R0-locked"):
            continue
        s = st.extra["settings"][st.choice[0, -1]]
        sec = st.extra["fit_seconds"]
        rows.append({"h": h, "model": name, "fit_seconds_all_blocks": sum(sec.values()), "refresh_seconds": sec[max(sec)],
                     "design": s.design, "solver": s.solver, "alpha": s.alpha, "parameters": s.size[0], "trials": len(st.extra["settings"]),
                     "test_blocks_without_forecast": int((st.choice[0, -17:] < 0).sum())})
    return pd.DataFrame(rows)


def records(res: dict, ref: pd.DataFrame, ds: Designs, ctx, cfg: dict, snapshot: str) -> pd.DataFrame:
    """One row per model, origin and horizon in the storage schema of the spec."""
    # REQ: HR-SPEC-§3 (storage schema), HR-SPEC-§4.3 and HR-PAPER §3.2 (unpenalized, penalized and calibrated forecasts apart)
    out, inp = [], ds.inp
    mask = np.array(["".join("1" if q else "0" for q in r) for r in inp.group_ok])
    age = ds.age.max(1)
    every = (ctx.dates + pd.Timedelta(hours=18)).tz_localize("Asia/Seoul")
    seen = pd.DatetimeIndex(audit.availability(ctx, inp, every, snapshot))
    if (seen > every).any():
        raise ValueError("an input became available after the cutoff")
    vs = np.array(starts(cfg, len(ctx.dates)))
    for (h, name), (st, _) in res.items():
        if name == "level" or "|" in name:
            continue
        r = ref[ref["h"] == h]
        at, day = r["pos"].to_numpy(), ctx.dates[r["pos"].to_numpy()]
        k = np.searchsorted(vs, at, side="right") - 1
        full = name != "R0-locked"
        out.append(pd.DataFrame({
            "asset_id": "005930", "exchange": "KRX", "model_id": name, "origin_ts": day, "cutoff_ts": every[at], "horizon": h,
            "label_end_ts": ctx.dates[at + h], "feature_available_ts": seen[at], "valid_mask": mask[at], "age": age[at],
            "target": r["y"].to_numpy(), "m_hist": r["m"].to_numpy(), "mu_lower": st.base[0, at] if full else r["m"].to_numpy(),
            "mu_unpenalized": st.base[0, at] + st.d_raw[0, at] if full else np.nan,
            "mu_penalized": st.base[0, at] + st.d[0, at] if full else np.nan, "lam": st.lam[0, k] if full else np.nan,
            "mu": st.served[0, at], "seed": cfg["seed"],
            "universe_version": "single_005930", "snapshot_hash": ctx.snapshot["sha256"]}))
    return pd.concat(out, ignore_index=True)


def register(res: dict, ds: Designs, ctx, cfg: dict) -> None:
    """The 1-day fits of the last window with everything the spec asks to keep. None of them is deployed."""
    # REQ: HR-SPEC-§11.2 (registry: schema, scaler, basis, pairs, config, shrinkage, cutoff, availability hash)
    reg, n = Registry(OUT / "artifacts" / "registry"), len(ctx.dates)
    v = starts(cfg, n)[-1]
    chash = rr.config_hash(cfg)
    for name in ("H0", "H1", "H2", "H3"):
        st = res[1, name][0]
        s = st.extra["settings"][st.choice[0, -1]]
        x, cols, _ = ds.get(s.design, v)
        sr = Series(1, ["real"], ctx.frame["y_h1"].to_numpy(float)[None])
        target = sg.linear_target(sr, cfg) if name == "H0" else sr.y - st.base
        terms, _ = sg.coefficients(name, s, sr, 0, target, ds, v, cfg, np.arange(v, n))
        design = x[v:n]
        slope = [float(np.polyfit(design[:, j], terms[:, j], 1)[0]) if design[:, j].std() > 1e-12 else 0.0 for j in range(len(cols))]
        fit_rows = x[ds.inp.lookback - 1: v - 1]
        payload = json.dumps({
            "model": name, "horizon": 1, "design": s.design, "solver": s.solver, "alpha": s.alpha, "input_schema": ds.inp.columns,
            "columns": cols, "scaler": {"mean": fit_rows.mean(0).tolist(), "sd": fit_rows.std(0).tolist()}, "coefficients": slope,
            "basis_windows": [1, 5, 20, 120], "pair_list": cfg["pairs"], "shrink": float(st.lam[0, -1]),
            "fold_cutoff": str(ctx.dates[v].date()), "feature_availability_hash": ctx.snapshot["sha256"]}).encode()
        model_id = f"hr_chin_{name.lower()}_h1_{hashlib.sha256(payload).hexdigest()[:8]}"
        if all(e.model_id != model_id for e in reg.entries()):
            reg.add(model_id, payload, chash, ctx.snapshot["sha256"], str(ctx.dates[v].date()))


def main() -> int:
    t0 = time.perf_counter()
    cfg = rr.load_config(CONFIG)
    rc = rr.load_config(Path(cfg["inputs"]))
    ctx = rr.context(rc)
    ds = Designs(rr.make_inputs(ctx, rc, "cpu"), cfg)
    synth = pd.read_csv("experiments/hr_chin_synthetic/judgement.csv").query("windows == 'five' and method == @cfg['selection']['primary']")
    gates = synth.set_index("model")["passes"].astype(str).eq("True")
    names = ["H0", "H1", "H1-nn", "H2", "H2-enet", "H2-glasso", "H2-hered", "H3"]
    r0 = locked_r0(ctx, ds.inp, rc, cfg)
    res = fit(ctx, ds, cfg, names, r0)
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)

    old = saved_forecasts(ctx)
    ref = old[old["model"] == "hist_mean"].sort_values(["h", "pos"])
    parts, extra, same_mean, same_r0 = [], [], {}, {}
    for (h, name), (st, low) in res.items():
        r = ref[ref["h"] == h]
        at = r["pos"].to_numpy()
        level = res[h, "level"][0]
        if name == "level":
            same_mean[h] = float(np.abs(level[0, at] - r["m"].to_numpy()).max())  # REQ: HR-SPEC-§3.1
            continue
        if name == "R0-locked":  # REQ: HR-SPEC-§10 D0
            q = old[(old["model"] == "R0") & (old["h"] == h)].sort_values("pos")
            same_r0[h] = float(np.abs(st.served[0, at] - q["mu"].to_numpy()).max())
            continue
        y, mu, base, d = r["y"].to_numpy(), st.served[0, at], st.base[0, at], np.nan_to_num(st.d[0, at])
        parts.append(r.assign(model=name, mu=mu, mu_raw=base + d))
        extra.append({"model": name, "h": h, "lower": low or "hist_mean", "lam_mean": st.lam[0, -17:].mean(),
                      "lam_zero_windows": int((st.lam[0, -17:] == 0).sum()), **added(y, base, mu, d, h)})
        if "|" not in name and "+" not in name and name != "pair-only":
            k = np.searchsorted(starts(cfg, len(ctx.dates)), at, side="right") - 1
            unpen = base + np.nan_to_num(st.d_raw[0, at])
            b2 = ((y - r["m"].to_numpy()) ** 2).sum()
            extra[-1]["r2_unpenalized"] = 1 - ((y - unpen) ** 2).sum() / b2
            for c in ("lam_eta0", "lam_guard", "lam_etagrid"):
                parts.append(r.assign(model=f"{name}|{c[4:]}", mu=base + st.extra[c][0, k] * d, mu_raw=base + d))
    keep = ["hist_mean", "R0", "R1-sparse", *sum(rae.OLD.values(), [])]
    long = pd.concat([old[old["model"].isin(keep)], *parts], ignore_index=True)
    rows = [{"model": k, "h": h, **rae.describe(g.sort_values("pos"), h)} for (k, h), g in long.groupby(["model", "h"], sort=False)]
    t = pd.DataFrame(rows).merge(pd.DataFrame(extra), on=["model", "h"], how="left")
    t = t.merge(split_periods(long, ds), on=["model", "h"], how="left")
    snap = rc.get("price_snapshot", rc["snapshot"])
    t = t.merge(rae.money(long, ctx, snap), on=["model", "h"], how="left")
    px = backtest.load_prices(Path("data/clean") / snap, str(ctx.cfg.p_start))
    pred = long.rename(columns={"h": "horizon", "mu": "loc"})[["model", "horizon", "date", "loc"]]
    trade = pd.concat([backtest.evaluate(pred, px, c)[0].assign(cost_per_side=c) for c in (0.0, 0.0015)])
    trade.to_csv(OUT / "trading.csv", index=False)
    t["role"] = t["h"].map(lambda h: role(h, cfg))
    main_rows = t["model"].isin([*names, *ON_R0])
    for r in t["role"].unique():  # the multiplicity family: the stages of one role
        q = main_rows & (t["role"] == r)
        t.loc[q, "p_holm"] = rae.holm(t.loc[q, "p_hac"])
        t.loc[q, "add_p_holm"] = rae.holm(t.loc[q, "add_p_hac"])
    t.to_csv(OUT / "metrics.csv", index=False)
    long.to_parquet(OUT / "artifacts" / "predictions_long.parquet", index=False)

    led, gaps = [], {}
    for h in ctx.horizons:
        sr = Series(h, ["real"], ctx.frame[f"y_h{h}"].to_numpy(float)[None])
        for label, name in [(n, n) for n in CORE] + [(k, n) for k, (n, _) in ON_R0.items() if n in CORE]:
            q, gaps[f"{label}/h{h}"] = ledger(name, res[h, label][0], sr, ds, cfg)
            led.append(q.assign(stage=label))
    led = pd.concat(led, ignore_index=True)
    led.to_parquet(OUT / "ledger_terms.parquet", index=False)
    pairs = led.dropna(subset=["beta"]).groupby(["stage", "h", "term"])
    pairs.agg(beta=("beta", "mean"), sign_agreement=("beta", lambda b: abs(np.sign(b).mean())), share=("sum_abs_share", "mean"),
              purified_share=("purified_share", "mean"), shift_first=("shift_01sd_first", "mean"),
              shift_second=("shift_01sd_second", "mean")).reset_index().to_csv(OUT / "ledger_pairs.csv", index=False)
    n = len(ctx.dates)
    labels = {c: c for c in CORE} | {k: a for k, (a, _) in ON_R0.items() if a in CORE}
    series = {h: Series(h, ["real"], ctx.frame[f"y_h{h}"].to_numpy(float)[None]) for h in ctx.horizons}
    fit_of = audit.fits(res, labels, series, ds, cfg)
    file_gap = audit.daily_ledger(fit_of, res, ds, n, cfg["grid"]["step"], OUT / "artifacts" / "ledger_daily.parquet")
    print("daily ledger, gap after reading back", file_gap, flush=True)
    moved = {g: locked_r0(ctx, ds.inp, rc, cfg, g) for g in LINEAR_ROLES}
    audit.perturbation({k: q for k, q in fit_of.items() if k[0] in SHOWN}, res, ds, cfg, n, r0, moved).to_csv(OUT / "perturbation.csv", index=False)
    audit.residual_shift(fit_of, res, labels, series, ds, cfg).to_csv(OUT / "residual_shift.csv", index=False)
    audit.latency(ctx, rc, cfg, fit_of, ["H0", "H0>H1", "H0>H2", "H0>H1>H3"], n).to_csv(OUT / "latency.csv", index=False)
    resources(res, ds, cfg).to_csv(OUT / "resources.csv", index=False)
    records(res, ref, ds, ctx, cfg, snap).to_parquet(OUT / "artifacts" / "predictions.parquet", index=False)
    register(res, ds, ctx, cfg)
    ess = []  # REQ: HR-SPEC-§8 (a weighting diagnostic, not an effective sample size of the time series)
    for v in starts(cfg, len(ctx.dates))[-17:]:
        for k, x in cfg["decay"].items():
            rows = train_rows(np.ones(len(ctx.dates), bool), v, 1, x if k == "roll5y" else None)
            w = decay_weights(rows, v, x if k.startswith("half") else None)
            ess.append({"block": v, "decay": k, "rows": len(rows), "kish": w.sum() ** 2 / (w ** 2).sum()})
    pd.DataFrame(ess).to_csv(OUT / "kish.csv", index=False)

    # REQ: HR-SPEC-§10 (hold the expansion without a real gain or a passed synthetic gate)
    one = t[t["h"] == 1].set_index("model")["r2_add"]
    ways = {"H2": ("H2", "R0+H2"), "H3": ("H3", "R0+H1+H3")}
    expand = any(gates[k] and (one.reindex(list(w)) > 0).any() for k, w in ways.items())
    controls = {k: {"synthetic_gate": bool(gates[k]), "h1_r2_add": one.reindex([k, f"R0+{k}"]).to_dict()} for k in ("H2-enet", "H2-glasso", "H2-hered")}
    decision = {"synthetic_gate": {k: bool(gates[k]) for k in ways}, "h1_r2_add": one.reindex(list(sum(ways.values(), ()))).to_dict(),
                "expand_to_H4_H5": bool(expand), "controls": controls, "held": HELD + ["A1", "A2"], "rule": cfg["expansion"]["needs"]}
    choices = {f"{n}/h{h}": {"choice": st.choice[0].tolist(), "lam": st.lam[0].round(5).tolist()}
               for (h, n), (st, _) in res.items() if n not in ("level", "R0-locked")}
    peak = peak_memory_mb()
    mf.write_json(OUT / "manifest.json", {
        "written_at": mf.utc_now(), "config_file": CONFIG.as_posix(), "config_file_sha256": mf.sha256_lf(CONFIG), "config": cfg,
        "inputs_config_sha256": mf.sha256_lf(Path(cfg["inputs"])), "code_sha256": {
            p.as_posix(): mf.sha256_lf(p) for p in sorted(Path("src/tchin/hr").glob("*.py"))},
        "snapshot": ctx.snapshot, "p_start": str(ctx.cfg.p_start), "last_origin": str(ctx.dates[-1].date()), "seed": cfg["seed"],
        "max_gap_to_saved_mean": same_mean, "max_gap_to_saved_r0": same_r0, "max_ledger_gap": gaps, "daily_ledger_gap": file_gap, "networks": neural_summary(), "decision": decision, "choices": choices,
        "seconds": time.perf_counter() - t0, "peak_memory_mb": peak, "environment": mf.environment(),
        "saved_results": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (f"{SAVED.as_posix()}/predictions.parquet", SAVED_R1.as_posix())},
        "scope": "development windows only; the locked period P is not used", **mf.git_info()})
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 500)
    for c in ("r2", "r2_raw", "r2_add", "add_p_hac", "add_p_cw", "lam_mean", "better_folds", "up_precision", "down_precision",
              "final_krw", "final_krw_cost15bp"):
        print(f"\n{c}\n" + t.pivot(index="model", columns="h", values=c).round(4).to_string())
    print(json.dumps({"gap_to_saved_mean": same_mean, "gap_to_saved_r0": same_r0, "ledger_gap": max(gaps.values()), **decision}, indent=1, default=str))
    print("seconds", round(time.perf_counter() - t0), "peak MB", peak)
    return 0


if __name__ == "__main__":
    sys.exit(main())
