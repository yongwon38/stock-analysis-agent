"""STDF-Net on realized returns of the development windows (STDF-SPEC §8, §10, §11). Run after stdf/synthetic.py.

    python -m src.tchin.stdf.evaluate

Rules are fixed in configs/stdf_net.yaml. Research evaluation, not an order path. Taxes are not included.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.evaluation.portfolio import rank_ic
from src.tchin.hr.core import Setting
from src.tchin.hr.panel import Work, levels
from src.tchin.ra.shortcuts import MARKET
from src.tchin.stdf import explain
from src.tchin.stdf import models as M
from src.tchin.stdf import panel as P
from src.tchin.stdf import report as R
from src.tchin.stdf.data import CONFIG, Data, basis, load, seen
from src.tchin.train import manifest as mf

OUT, SYN = Path("experiments/stdf_net"), Path("experiments/stdf_net_synthetic")


class Book:
    """All forecasts of one run: (target, model) -> full prediction, NaN before the first block."""

    def __init__(self, d: Data):
        self.d, self.mu, self.st, self.seconds = d, {}, {}, {}
        self.h = {**d.cfg["targets"], "h5": 5, "h20": 20, "h60": 60, "h120": 120}
        self.lvl = {k: M.level(d, d.y[k], h) for k, h in self.h.items()}

    def add(self, t: str, name: str, mu: np.ndarray) -> None:
        self.mu[t, name] = np.asarray(mu, float)

    def family(self, t: str, f: M.Family, controls: bool = False) -> None:
        """Both bases, the uncalibrated forecast, and for the main models the other selection rules."""
        y, h, lvl = self.d.y[t], self.h[t], self.lvl[t]
        st = M.finish(self.d, f, y, h, lvl, lvl)
        self.st[t, f.name] = (f, st)
        self.add(t, f.name, st.served[0])
        self.add(t, f.name + "|raw", np.where(np.isfinite(st.d[0]), lvl + st.d[0], np.nan))
        self.add(t, f.name + "|R0", M.finish(self.d, f, y, h, self.mu[t, "R0"], lvl).served[0])
        if controls:
            for m in ("fixed", "se0"):
                self.add(t, f"{f.name}|{m}", M.finish(self.d, f, y, h, lvl, lvl, m).served[0])


def fit_sessions(b: Book) -> None:
    """S0 to S3: the unchanged R0 procedure on each target and cutoff."""
    # REQ: STDF-SPEC-§2.2, STDF-SPEC-§10 S0~S3
    d, raw = b.d, {}
    for t, h in b.h.items():
        served, raw[t] = M.r0(d, d.x["close"], d.y[t], h, raw=True)
        b.add(t, "R0", served)
        b.add(t, "R0|raw", raw[t])
        b.add(t, "zero", np.zeros(d.n))
    b.add("CC", "SUM", b.mu["N", "R0"] + b.mu["D", "R0"])  # same cutoff, same origins
    # REQ: STDF-SPEC-§8.1 (session sum with its own CC calibrator as a separate candidate)
    b.family("CC", M.Family("SUM-calibrated", (raw["N"] + raw["D"])[None], [Setting("sum", "ridge", 1.0)], 0))
    for t in ("D", "OO", "N"):  # N at the preopen cutoff only checks the timing of the inputs; it cannot be traded
        for x, name in (("preopen", "P"), ("preopen_wide", "P-wide"), ("close_wide", "C-wide")):
            b.add(t, name, M.r0(d, d.x[x], d.y[t], b.h[t]))


def fit_single(b: Book) -> dict:
    """L0, L1, K0, K1 on every target; the filters on one-day targets only."""
    d, paths, q = b.d, {}, b.d.cfg["lag"]
    for t, h in b.h.items():
        y, one = d.y[t], t in d.cfg["targets"]
        t0 = time.perf_counter()
        b.family(t, M.fixed_lag(d, y, h), controls=t == "CC")
        b.seconds[t, "L0"] = time.perf_counter() - t0
        if one:
            for k, bins in q["controls"].items():
                b.family(t, M.fixed_lag(d, y, h, basis(bins), f"L0-{k}"))
            b.family(t, M.fixed_lag(d, y, h, basis(half_lives=q["half_lives"]), "L0-halflife"))
            t0 = time.perf_counter()
            b.family(t, M.smooth_lag(d, y, h))
            b.family(t, M.low_rank_lag(d, y, h))
            b.seconds[t, "L1"] = time.perf_counter() - t0
            paths[t] = M.garch_variance(d, y, h)
        t0 = time.perf_counter()
        for f in M.drift(d, y, h, d.x["close"], paths[t][2] if one else None).values():
            b.family(t, f, controls=t == "CC" and f.name == "K-dlm")
        b.seconds[t, "K"] = time.perf_counter() - t0
        print("single", t, flush=True)
    return paths


def by_industry(d: Data, p: P.Panel, name: str, y: np.ndarray, mu: np.ndarray, lvl: np.ndarray, sig: np.ndarray, see: np.ndarray) -> list[dict]:
    """Panel score per industry, each day weight one. The industry names are those of today."""
    # REQ: STDF-SPEC-§6.3 (Samsung, the whole panel and industries apart)
    q = pd.read_parquet(d.cfg["panel"]["industries"]).drop_duplicates("symbol").set_index("symbol")["industry"]
    group, rows = q.reindex(p.symbols).fillna("unknown").to_numpy(), []
    for g in np.unique(group):
        who = see & (group == g)[:, None]
        e, m = (P.day_mean(((y - k) / sig) ** 2, who)[d.first_test:] for k in (mu, lvl))
        ok = np.isfinite(e)
        if ok.sum() >= 250:
            lo, hi = block_bootstrap_ci((e - m)[ok], 20)
            rows.append({"industry": g, "model": name, "stocks": int(who.any(1).sum()), "stock_days": int(who.sum()), "days": int(ok.sum()),
                         "r2": 1 - e[ok].sum() / m[ok].sum(), "lo": -hi / m[ok].mean(), "hi": -lo / m[ok].mean()})
    return rows


def fit_panel(b: Book) -> tuple[pd.DataFrame, dict]:
    """F0 and F1 for both panel sizes; Samsung with its own choice and lambda, the panel with one for all stocks."""
    # REQ: STDF-SPEC-§6, STDF-SPEC-§10 F0, F1, STDF-SPEC-§11.3 (Samsung and the panel side by side)
    d, c, rows, keep, industry = b.d, b.d.cfg["panel"], [], {}, []
    kospi = np.append(seen(d.frame, MARKET)[1:], np.nan)
    for size in c["sizes"]:
        p = P.load(d, size)
        wk = Work(p, None, size, d.cfg)
        z_f, main = P.factor_inputs(d, P.factors(p, wk.member, p.y["CC"], "loo")[0]), size == c["primary_size"]
        for t, h in d.cfg["targets"].items():
            y, lvl = p.y[t], levels(p.y[t], h, d.hr)
            jobs = [("direct", None), ("direct-partial", None)]
            for f in c["factors"] if main else ["loo"]:
                if f != "kospi" or t == "CC":  # the KOSPI open is not in the data
                    jobs += [("F0", f), ("F1", f)]
            for kind, f in jobs:
                t0 = time.perf_counter()
                r = P.walk(d, wk, y, h, kind, P.factors(p, wk.member, y, f, kospi) if f else None, z_f)
                name = kind + (f"-{f}" if f not in (None, "loo") else "") + ("" if main else f"@{size}")
                default = int(np.argmin([abs(np.log(q.alpha) - np.log(d.cfg["fixed_alpha"])) for q in r["settings"]]))
                b.family(t, M.Family(name, r["c"][:, 0].astype(float), r["settings"], default))
                g = P.finish(d, wk, r["c"], r["settings"], y, h, lvl)
                b.add(t, name + "|panel", g["mu"][0])
                b.seconds[t, name] = time.perf_counter() - t0
                see = g["see"].copy()
                see[:, : d.first_test] = False
                e, m = (P.day_mean(((y - q) / g["sig"]) ** 2, see)[d.first_test:] for q in (g["mu"], lvl))
                ok = np.isfinite(e)
                lo, hi = block_bootstrap_ci((e - m)[ok], 20)
                w = np.where(see, 1.0, np.nan)
                ic = rank_ic(pd.DataFrame((g["mu"] * w).T[d.first_test:]), pd.DataFrame((y * w).T[d.first_test:]), h)
                row = {"size": size, "target": t, "model": name, "r2_members": 1 - e[ok].sum() / m[ok].sum(), "lo": -hi / m[ok].mean(),
                       "hi": -lo / m[ok].mean(), "lam": g["lam"][-17:].mean(), "stock_days": int(see.sum()),
                       "rank_ic": ic.get("rank_ic"), "rank_ic_t": ic.get("rank_ic_t")}
                if f:
                    row |= parts_r2(d, r, y, h, see)
                rows.append(row)
                if main and t == "CC" and f in (None, "loo"):
                    keep[name] = r
                    industry += by_industry(d, p, name, y, g["mu"], lvl, g["sig"], see)
            print("panel", size, t, flush=True)
    return pd.DataFrame(rows), keep | {"industry": pd.DataFrame(industry)}


def parts_r2(d: Data, r: dict, y: np.ndarray, h: int, see: np.ndarray) -> dict:
    """Out-of-sample R2 of the factor forecasts and of the residual forecasts at the fixed setting, for diagnosis."""
    # REQ: STDF-SPEC-§11.1 (factor / residual / total loss)
    s, out = slice(d.first_test, None), {}
    for j, k in enumerate(("market", "semiconductor")):
        f, m, q = (a[j, s] for a in (r["f"], r["common"]["mean"], r["common"]["ridge"]))
        ok = np.isfinite(f)
        out[f"r2_factor_{k}"] = 1 - ((f - q)[ok] ** 2).sum() / ((f - m)[ok] ** 2).sum()
    a = y - np.einsum("atk,akt->at", r["beta"], r["f"][r["which"]])
    i = next(k for k, q in enumerate(r["settings"]) if q.alpha == 1.0)
    lvl = levels(a, h, d.hr)
    e, m = (np.nansum(P.day_mean((a - q) ** 2, see)) for q in (r["resid"][i], lvl))
    return out | {"r2_residual": 1 - e / m, "samsung_residual_share_of_variance": float(np.nanvar(a[0, s]) / np.nanvar(y[0, s]))}


def combine(b: Book, gate: dict) -> dict:
    """The rule of the config decides which modules may enter T0; the automatic choice reads past blocks only."""
    # REQ: STDF-SPEC-§10 T0, T1, U0
    d, c, y, r0, out = b.d, b.d.cfg["combine"], b.d.y["CC"], b.mu["CC", "R0"], {}
    s = slice(d.first_test, None)
    ok = np.isfinite(y[s])
    for module, model in c["modules"].items():
        diff, base = ((y - b.mu["CC", model])[s] ** 2 - (y - r0)[s] ** 2)[ok], ((y - r0)[s][ok] ** 2).mean()
        lo, hi = (0.0, 0.0) if np.allclose(diff, 0) else block_bootstrap_ci(diff, c["block"])
        out[module] = {"model": model, "synthetic": gate[module]["passes"], "r2_inc": -diff.mean() / base, "r2_inc_lo": -hi / base,
                       "r2_inc_hi": -lo / base, "passes": bool(gate[module]["passes"] and -hi / base > 0)}
    b.add("CC", "U0", np.mean([b.mu["CC", m] for m in c["u0"]], axis=0))
    err = pd.DataFrame({m: (y - b.mu["CC", m])[s][ok] for m in c["u0"]})  # REQ: STDF-SPEC-§10 U0
    names = ["R0", *c["modules"].values()]
    f = M.Family("T0-auto", np.stack([b.mu["CC", m] for m in names]), [Setting(m, "served", 1.0, size=(i, 1, 0)) for i, m in enumerate(names)], 0)
    st = M.finish(d, f, y, 1, r0, b.lvl["CC"])
    b.add("CC", "T0-auto", st.served[0])
    passed = [m for m, q in out.items() if q["passes"]]
    return {"modules": out, "u0_error_correlation": err.corr().to_dict(), "u0_error_variance": err.var().to_dict(), "passed": passed, "T0": "to be fitted" if len(passed) > 1 else "not fitted: fewer than two modules passed",
            "T1": "not fitted: T0 has not beaten R0", "auto_choice": [names[i] for i in st.choice[0, -17:]], "auto_lambda": st.lam[0, -17:].tolist()}


def corrected_effect(d: Data, b: Book) -> tuple[pd.DataFrame, list[str]]:
    """D0: R0 on the old and on the corrected snapshot, scored on the same days against both label versions."""
    # REQ: STDF-SPEC-§3, STDF-SPEC-§10 D0
    old, rows = load(d.cfg["before_snapshot"]), []
    used = {}
    for t, h in b.h.items():
        o = pd.DataFrame({"y_old": old.y[t], "m_old": M.level(old, old.y[t], h), "old": M.r0(old, old.x["close"], old.y[t], h)}, index=old.dates)
        f = pd.DataFrame({"y_new": d.y[t], "m_new": b.lvl[t], "new": b.mu[t, "R0"]}, index=d.dates).iloc[d.first_test:].join(o, how="outer")
        f = f[f.index >= d.dates[d.first_test]]
        both = f.dropna()
        used[t] = [str(q.date()) for q in f.index.difference(both.index)]
        r2 = lambda y, m, q: 1 - ((both[y] - both[q]) ** 2).sum() / ((both[y] - both[m]) ** 2).sum()  # noqa: E731, B023
        rows.append({"target": t, "n": len(both), "before": r2("y_old", "m_old", "old"), "after": r2("y_new", "m_new", "new"),
                     "old_forecast_on_new_labels": r2("y_new", "m_new", "old"),
                     "labels_changed_over_5bp": int((both["y_new"] - both["y_old"]).abs().gt(5e-4).sum())})
    return pd.DataFrame(rows), used["CC"]


def main() -> int:
    t0, d = time.perf_counter(), load()
    gate = json.loads((SYN / "manifest.json").read_text(encoding="utf-8"))
    if gate["snapshot_sha256"] != d.sha256 or json.loads(json.dumps(d.cfg)) != gate["config"]:
        raise SystemExit("the synthetic run used another snapshot or config")
    b = Book(d)
    fit_sessions(b)
    paths = fit_single(b)
    panel, keep = fit_panel(b)
    decision = combine(b, gate["gates"])
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"target": t, "h": b.h[t], "model": k, **R.score(d, d.y[t], mu, b.lvl[t], b.mu[t, "R0"], b.h[t])}
                  for (t, k), mu in b.mu.items()]).to_csv(OUT / "results.csv", index=False)
    panel.to_csv(OUT / "panel.csv", index=False)
    keep["industry"].to_csv(OUT / "industry.csv", index=False)
    checks = explain.save(b, keep, OUT)
    R.pairs(b).to_csv(OUT / "pairs.csv", index=False)
    effect, excluded = corrected_effect(d, b)
    effect.to_csv(OUT / "d0_snapshot_effect.csv", index=False)
    pd.DataFrame(R.slopes(d, b.mu["CC", "R0"])).to_csv(OUT / "d1_session_slopes.csv", index=False)
    R.distributions(b, paths, keep).to_csv(OUT / "distributions.csv", index=False)
    econ, curves = R.money(b)
    econ.to_csv(OUT / "economics.csv", index=False)
    curves.to_parquet(OUT / "artifacts" / "equity.parquet")
    led, gap = R.ledger(b, keep)
    led.to_parquet(OUT / "artifacts" / "ledger.parquet", index=False)
    s = slice(d.first_test, None)
    pd.concat([pd.DataFrame({"target_id": t, "model": k, "origin": d.dates[s], "information_set": "preopen" if k in ("P", "P-wide") else "close",
                             "y": d.y[t][s], "m": b.lvl[t][s], "mu": mu[s]}) for (t, k), mu in b.mu.items()],
              ignore_index=True).to_parquet(OUT / "artifacts" / "predictions.parquet", index=False)
    pd.DataFrame([{"target": t, "model": k, "block": v, "choice": st.choice[0, i], "lambda": st.lam[0, i],
                   "setting": str(f.settings[st.choice[0, i]]) if st.choice[0, i] >= 0 else ""}
                  for (t, k), (f, st) in b.st.items() for i, v in enumerate(d.starts)]).to_csv(OUT / "choices.csv", index=False)
    mf.write_json(OUT / "manifest.json", {
        "written_at": mf.utc_now(), "config": d.cfg, "config_sha256": mf.sha256_lf(CONFIG), "snapshot": d.cfg["snapshot"], "snapshot_sha256": d.sha256,
        "seed": d.cfg["seed"], "targets": d.cfg["targets"], "cutoffs": d.cfg["cutoffs"], "calendar": "XKRX sessions with a Samsung close",
        "first_origin": str(d.dates[d.first_test].date()), "last_origin": str(d.dates[-1].date()),
        "train_window": "expanding from 2000-01-04, refit every 250 days",
        "label_maturity": "only labels that ended before the block; filters add a label on the day it is known", "decision": decision,
        "d0_excluded_origins_cc": excluded, "ledger_largest_gap": gap, "fallback": "historical mean when lambda is 0",
        "explanation_checks": checks,
        "artifacts_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((OUT / "artifacts").glob("*.parquet"))},
        "code_sha256": {f.as_posix(): mf.sha256_lf(f) for f in sorted(Path("src/tchin/stdf").glob("*.py"))},
        "resources": R.resources(d) | {"seconds_total": time.perf_counter() - t0, "seconds": {f"{t}/{k}": v for (t, k), v in b.seconds.items()}},
        "scope": "development windows only; the locked period P is not used", "environment": mf.environment(), **mf.git_info()})
    print(json.dumps(decision, indent=1), gap, excluded, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
