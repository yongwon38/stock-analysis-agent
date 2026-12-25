"""Planted signals on the real X: representation, estimation and selection apart (HR-SPEC §9).

    python -m src.tchin.hr.synthetic

    Y = sqrt(rho) S(X) + sqrt(1 - rho) eps;  S is scaled with days before the first outer test window only.

The realized return is never read. The oracle S is an evaluation reference; "direct" gives a ridge the exact feature but
the synthetic target, "basis" gives it the right variables with unknown lags.
"""
from __future__ import annotations

import argparse
import sys
import time
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.hr import single as sg
from src.tchin.hr.core import METHODS, Series, Setting, block_level, best_validation_gain, serve, starts
from src.tchin.hr.features import OWN, Designs
from src.tchin.hr.neural import LOG
from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf

CONFIG = Path("configs/hr_chin.yaml")
OUT = Path("experiments/hr_chin_synthetic")
CLOSED = ["H0", "H1", "H2", "H2-enet", "H2-glasso", "H2-hered", "H3", "H4", "H4-basis", "H5"]
NEURAL = ["H1-nn", "H4-rank", "H5-gate"]
VARIABLES = {"linear5": ("samsung",), "nvda_x_fx": ("nvda", "usd_krw"), "regime_sign": ("samsung", "vix_level"), "regime_centered": ("samsung", "vix_level"),
             "nonlinear_lag": ("samsung",), "incremental": ("samsung", "nvda", "usd_krw"), "off_window_pair": ("nvda", "usd_krw")}


def signals(ds: Designs, scale_end: int) -> pd.DataFrame:
    """S(X) from days <= t, mean 0 and variance 1 over the days before ``scale_end``."""
    # REQ: HR-SPEC-§9.1 (train-only scale; the later windows keep their own realized signal strength)
    u = ds.stage(scale_end)[1]
    sam, nv, fx = (u[:, ds.at[k]] for k in ("samsung", "nvda", "usd_krw"))
    vix = ds.inp.frame["index_vix_close"].ffill(limit=5)
    calm = np.where(vix > vix.rolling(250, min_periods=60).median(), -1.0, 1.0)

    def unit(x: np.ndarray) -> np.ndarray:
        fit = x[ds.inp.lookback - 1: scale_end]
        return (x - fit.mean()) / fit.std()

    # REQ: HR-SPEC-§9.1 (target trend x centered observed volatility regime); regime_sign keeps the earlier report's +-1
    level = np.nan_to_num(ds.regime_raw[:, 0])
    centered = level - level[ds.inp.lookback - 1: scale_end].mean()
    lin, pair = unit(sam[:, 1]), unit(nv[:, 1] * fx[:, 1])
    s = pd.DataFrame({"linear5": lin, "nvda_x_fx": pair, "regime_sign": unit(sam[:, 1] * calm),
                      "regime_centered": unit(sam[:, 1] * centered),
                      "nonlinear_lag": unit(np.tanh(sam[:, 0]) * np.tanh(sam[:, 2]) + 0.5 * np.abs(sam[:, 1])),
                      "incremental": unit(0.8 * lin + 0.6 * pair),
                      "off_window_pair": unit(nv[:, 0] * fx[:, 2])})  # a pair the 5-day scalar does not contain exactly
    s.iloc[: ds.inp.lookback - 1] = np.nan
    return s


def make_series(ds: Designs, cfg: dict) -> tuple[Series, dict[str, np.ndarray]]:
    """(horizon-1 series, planted part per key ``signal|rho|noise``)"""
    s = signals(ds, cfg["grid"]["first_test"])
    n = len(s)
    rng = np.random.default_rng(cfg["seed"])
    vol = np.exp(ds.regime_raw[:, 1])
    vol = np.nan_to_num(vol, nan=np.nanmedian(vol)) / np.sqrt(np.nanmean(vol[: cfg["grid"]["first_test"]] ** 2))
    normal = rng.standard_normal(n)
    noise = {"iid": normal, "fat": rng.standard_t(5, n) / np.sqrt(5 / 3), "vol": normal * vol}
    y, truth = {}, {}
    ok = s["linear5"].notna().to_numpy()

    def add(sig: str, rho: float, kind: str) -> None:
        key = f"{sig}|{rho:g}|{kind}"
        truth[key] = np.zeros(n) if rho == 0 else np.sqrt(rho) * s[sig].to_numpy()
        y[key] = np.where(ok, truth[key] + np.sqrt(1 - rho) * noise[kind], np.nan)

    for kind in noise:
        add("null", 0.0, kind)
        for sig in s:
            for rho in cfg["synthetic"]["rho"] if kind == "iid" else [cfg["synthetic"]["gate_rho"]]:
                add(sig, rho, kind)
    return Series(1, list(y), np.stack(list(y.values()))), truth


def known_design(ds: Designs, sig: str, truth: np.ndarray, kind: str):
    """Designs of the two diagnostic ridges for one planted signal."""
    # REQ: HR-SPEC-§9.1 (direct planted-feature ridge vs basis ridge)
    if kind == "direct":
        return lambda _n, _v: (truth[:, None], ["S"], np.zeros(1))
    at = [ds.at[g] for g in VARIABLES[sig]]

    def basis(_n: str, v: int):
        u = ds.stage(v)[1][:, at].reshape(len(truth), -1)
        prod = [u[:, a] * u[:, b] for a, b in combinations_with_replacement(range(u.shape[1]), 2)]
        x = np.column_stack([u, *prod])
        return x, [str(i) for i in range(x.shape[1])], np.arange(x.shape[1])

    return basis


def score(name: str, sr: Series, truth: dict, level: np.ndarray, mu: np.ndarray, raw: np.ndarray, lower: np.ndarray,
          windows: list[int], cfg: dict, lam: np.ndarray | None = None) -> list[dict]:
    g = cfg["grid"]
    days = np.concatenate([np.arange(g["first_test"] + w * g["step"], g["first_test"] + (w + 1) * g["step"]) for w in windows])
    rows = []
    for i, key in enumerate(sr.keys):
        sig, rho, noise = key.split("|")
        at = days[np.isfinite(sr.y[i, days])]
        y, m, f, r, b, s = (a[at] for a in (sr.y[i], level[i], mu[i], raw[i], lower[i], truth[key]))
        base = ((y - m) ** 2).sum()
        r2 = lambda x: float(1 - ((y - x) ** 2).sum() / base)  # noqa: E731
        o = r2(s)
        row = {"model": name, "signal": sig, "rho": float(rho), "noise": noise, "n": len(at), "r2_oracle": o, "r2_raw": r2(r),
               "r2_cal": r2(f), "r2_add": float(1 - ((y - f) ** 2).sum() / ((y - b) ** 2).sum()),
               "signal_error": float(np.mean((s - f) ** 2)), "amplitude": float(np.std(f - b)),
               "active": float(np.mean(np.abs(f - b) > 1e-12)), "lam": np.nan if lam is None else float(lam[i, -17:].mean())}
        if float(rho) > 0:
            defined = o >= cfg["synthetic"]["oracle_floor"]
            row["recovery"] = r2(f) / o if defined else np.nan
            row["recovery_raw"] = r2(r) / o if defined else np.nan
            row["noise_free"] = float(1 - ((s - f) ** 2).sum() / ((s - m) ** 2).sum())
            row["realized_snr"] = float(np.var(s) / np.var(y))
        rows.append(row)
    return rows


def chain(sr: Series, ds: Designs, cfg: dict, method: str, names: list[str]) -> dict:
    done = {}
    for name in names:
        lower = done.get(sg.BASE[name])
        done[name], D, _ = sg.run_stage(name, sr, lower, ds, cfg, method)
        done[name].extra["gain"] = best_validation_gain(sr, done[name].base, block_level(sr.y, 1, cfg), D, cfg,
                                                        [v for v in starts(cfg, sr.y.shape[1]) if v >= cfg["grid"]["first_test"]])
    return done


def judge(t: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The gate: median recovery over the judged signals at 3% (iid noise), per model, rule and window set."""
    s = cfg["synthetic"]
    a = t[(t["rho"] == s["gate_rho"]) & (t["noise"] == "iid") & t["signal"].isin(s["judged"])]
    key = ["windows", "method", "model"]
    j = a.groupby(key)[["recovery", "recovery_raw", "noise_free"]].median()
    j["worst"] = a.groupby(key)["recovery"].min()
    null = t[(t["signal"] == "null") & (t["noise"] == "iid")].set_index(key)
    j["null_r2_raw"], j["null_r2_cal"], j["null_active"] = null["r2_raw"], null["r2_cal"], null["active"]
    j["passes"] = j["recovery"] >= s["gate_recovery"]
    return j.reset_index()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    cfg = rr.load_config(CONFIG)
    rc = rr.load_config(Path(cfg["inputs"]))
    ctx = rr.context(rc)
    ds = Designs(rr.make_inputs(ctx, rc, "cpu"), cfg)
    sr, truth = make_series(ds, cfg)
    level = block_level(sr.y, 1, cfg)
    sets = {"five": cfg["synthetic"]["windows"], "all17": list(range(17))}
    rows, gains = [], []
    for method in METHODS:
        done = chain(sr, ds, cfg, method, CLOSED + (NEURAL if method == cfg["selection"]["primary"] else []))
        for name, st in done.items():
            for w, k in sets.items():
                rows += [r | {"method": method, "windows": w} for r in score(
                    name, sr, truth, level, st.served, st.base + np.nan_to_num(st.d), st.base, k, cfg, st.lam)]
            gains += [{"method": method, "model": name, "key": key, "best_validation_gain": float(np.nanmean(st.extra["gain"][i]))}
                      for i, key in enumerate(sr.keys)]
        print(method, "done", flush=True)
    one = [Setting("known", "ridge", 0.01)]  # one to a few dozen columns: a light fixed penalty
    for kind in ("direct", "basis"):
        for i, key in enumerate(sr.keys):
            sig = key.split("|")[0]
            if sig == "null":
                continue
            s1 = Series(1, [key], sr.y[i:i + 1])
            D, R, ss = known_walk(s1, level[i:i + 1], ds, cfg, known_design(ds, sig, truth[key], kind), one)
            st = serve(kind, s1, level[i:i + 1], level[i:i + 1], D, R, ss, 0, cfg, "fixed")
            for w, k in sets.items():
                rows += [r | {"method": "fixed", "windows": w} for r in score(
                    kind, s1, truth, level[i:i + 1], st.served, st.base + np.nan_to_num(st.d), st.base, k, cfg, st.lam)]
    t = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out / "recovery.csv", index=False)
    pd.DataFrame(gains).to_csv(a.out / "best_validation_gain.csv", index=False)
    j = judge(t, cfg)
    j.to_csv(a.out / "judgement.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 500)
    print(j.round(4).to_string())
    write_manifest(a.out, cfg, ctx, t0, {
        "models": {n: {"trials": len(sg.settings(n, cfg)[0]), "parameters": [s.size[0] for s in sg.settings(n, cfg)[0]]}
                   for n in CLOSED + NEURAL}, "series": sr.keys, "networks": neural_summary()})
    return 0


def neural_summary() -> list[dict]:
    if not LOG:
        return []
    g = pd.DataFrame(LOG).groupby(["kind", "width"])
    return g.agg(fits=("steps", "size"), models=("models", "sum"), parameters=("parameters", "max"), steps=("steps", "median"),
                 epochs=("epochs", "median"), peak_vram_mb=("peak_vram_mb", "max")).reset_index().to_dict("records")


def write_manifest(out: Path, cfg: dict, ctx, t0: float, more: dict) -> None:
    # REQ: HR-SPEC-§10 (results sheet: config hash, seed, horizon, split, fit time, parameter count)
    mf.write_json(out / "manifest.json", {
        "written_at": mf.utc_now(), "config_file_sha256": mf.sha256_lf(CONFIG), "config": cfg, "seed": cfg["seed"], "horizon": 1,
        "split": "blocks of 250 days from day 659; tests from day 1909", "snapshot": ctx.snapshot, "p_start": str(ctx.cfg.p_start),
        "code_sha256": {p.as_posix(): mf.sha256_lf(p) for p in sorted(Path("src/tchin/hr").glob("*.py"))},
        "seconds": time.perf_counter() - t0, "environment": mf.environment(), **mf.git_info(), **more})


def known_walk(sr: Series, level: np.ndarray, ds: Designs, cfg: dict, design, ss: list[Setting]):
    """The closed-form walk of ``single`` for a given design."""
    n = sr.y.shape[1]
    D, R = np.full((len(ss), 1, n), np.nan), np.full((len(ss), 1, n), np.nan)
    target = sr.y - level
    ok = np.isfinite(target[0])
    for v in starts(cfg, n):
        rows, out = sg.train_rows(ok, v, sr.h), np.arange(v, min(v + cfg["grid"]["step"], n))
        if len(rows) < cfg["grid"]["min_rows"]:
            continue
        x, _, g = design("known", v)
        f, raw, _ = sg._closed_form(np.nan_to_num(x), g, rows, target[:, rows], np.ones(len(rows)), out, ss, center=True)
        D[:, :, out], R[:, :, out] = f, raw[None]
    return D, R, ss


if __name__ == "__main__":
    sys.exit(main())
