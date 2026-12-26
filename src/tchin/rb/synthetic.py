"""Planted signals on the real inputs (RB-SPEC §7), and the labels of the earlier HR-CHIN test for H4 / H5.

    python -m src.tchin.rb.synthetic

Y = sqrt(rho) S(X) + sqrt(1 - rho) noise. S is scaled on days before the first test window and is used for scoring only.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tchin.rb import stages as S
from src.tchin.rb.bank import cum, shift
from src.tchin.stdf import models as M
from src.tchin.stdf.synthetic import gates, score, unit
from src.tchin.train import manifest as mf

OUT = Path("experiments/rb_hr_chin_synthetic")
PLANTED = {"leadlag": ["nvda[l1]*usd_krw[l5]"], "shock": ["shock_nvda[l1]*usd_krw[l0]"], "dependence": ["drho_ss_sox[x]*samsung[w5]"],
           "regime": ["vix_level[x]*samsung[w5]"], "diffuse": [f"nvda[l{a}]*usd_krw[l{b}]" for a in (0, 1) for b in (0, 5)]}


def signals(kit: S.Kit) -> dict[str, np.ndarray]:
    d, p, b = kit.d, kit.bank.prim, kit.bank
    u = lambda x: unit(x, d.first_test)  # noqa: E731
    prod = lambda x, y: np.nan_to_num(u(x) * u(y))  # noqa: E731
    f = lambda fam, name: b.x[fam][:, b.names[fam].index(name)]  # noqa: E731
    lead, mom = prod(shift(p["nvda"], 1), shift(p["usd_krw"], 5)), cum(p["samsung"], 5)
    return {"linear": u(mom),
            "relative": u(f("A", "rel_nvda_nasdaq_5d")),
            "relative_beta": u(f("A-beta", "rel_ss_skh_beta_5d")),
            "leadlag": u(lead),
            "leadlag_off": u(prod(shift(p["nvda"], 3), shift(p["usd_krw"], 8))),       # lags outside the dictionary
            "diffuse": u(sum(prod(shift(p["nvda"], a), shift(p["usd_krw"], q)) for a in (0, 1) for q in (0, 5))),
            "regime": u(u(mom) * np.where(np.nan_to_num(p["vix_level"]) > 0, -1.0, 1.0)),
            "shock": u(prod(shift(p["shock_nvda"], 1), p["usd_krw"])),
            "dependence": u(prod(p["drho_ss_sox"], mom)),
            "incremental": u(0.8 * u(mom) + 0.6 * u(lead))}


def noises(d, rng: np.random.Generator) -> dict[str, np.ndarray]:
    z = rng.standard_normal(d.n)
    vol = pd.Series(d.series["samsung"]).rolling(20, min_periods=5).std().bfill().to_numpy()
    shock = np.nan_to_num(unit(np.append(d.series["kospi"][1:], np.nan), d.first_test))  # the market move of the label day
    return {"normal": z, "t4": rng.standard_t(4, d.n) / np.sqrt(2), "volatility": z * vol / np.sqrt(np.mean(vol[: d.first_test] ** 2)),
            "market": np.sqrt(0.5) * (shock + rng.standard_normal(d.n))}


def lags_found(kit: S.Kit, st, fit: S.Fit, i: int, name: str) -> dict:
    """In the test blocks: is a planted product the largest coefficient, and has it the planted sign (negative for the regime reversal)?"""
    # REQ: RB-PAPER-§8.1 (correct lag and sign)
    dc = kit.dict["lag"]
    at, top, sign = [dc.names.index(q) for q in PLANTED[name]], [], []
    for k, v in enumerate(kit.d.starts):
        if v >= kit.d.first_test and st.choice[i, k] >= 0:
            b = fit.coef[v][st.choice[i, k], :, i]
            top.append(np.abs(b).argmax() in at)
            sign.append((b[at] * (-1 if name == "regime" else 1) > 0).mean())
    return {"planted_is_largest": float(np.mean(top)), "planted_sign_right": float(np.mean(sign))}


def run(kit: S.Kit, y: np.ndarray, truth: np.ndarray, keys: list[tuple], full: bool) -> list[dict]:
    """All stages for labels [e, n]. ``full``: also E5 and the slower stages."""
    d, rows = kit.d, []
    lvl = np.stack([M.level(d, q, 1) for q in y])

    def add(model: str, mu: np.ndarray, lam=None, extra=None) -> None:
        for i, (name, rho, noise) in enumerate(keys):
            got = score(d, y[i], mu[i], lvl[i], truth[i], model, name, rho, noise, np.nan if lam is None else float((lam[i, -17:] > 0).mean()))
            rows.extend(q | (extra(i, name) if extra and name in PLANTED else {}) for q in got)

    base = np.stack([S.linear(kit, q, 1) for q in y])
    add("E0", base)
    for f, name in zip(S.FAMILIES, ("E1", "E2", "E3", "E4"), strict=True):
        add(name, np.stack([S.linear(kit, q, 1, f) for q in y]))
    add("E1-beta", np.stack([S.linear(kit, q, 1, "A-beta") for q in y]))
    if full:
        e5 = np.stack([S.e5(kit, q, 1, m, S.all_subsets(kit, q, 1))[0] for q, m in zip(y, lvl, strict=True)])
        add("E5", e5)

    def stage(name: str, fit: S.Fit, found: bool = False) -> None:
        st = S.finish(d, name, y, 1, base, lvl, fit)
        add(name, st.served, st.lam, (lambda i, s: lags_found(kit, st, fit, i, s)) if found else None)

    for i in range(len(y)):  # the planted signal itself: what estimation alone loses
        if keys[i][1] > 0:
            a = d.cfg["ridge_grid"]
            fit = S.residual_walk(d, y[i:i + 1], 1, lvl[i:i + 1], lambda v, i=i: truth[i][:, None], a, [S.Setting("known", "ridge", q) for q in a], 4)
            st = S.finish(d, "known", y[i:i + 1], 1, lvl[i:i + 1], lvl[i:i + 1], fit)
            rows.extend(score(d, y[i], st.served[0], lvl[i], truth[i], "known", *keys[i], float((st.lam[0, -17:] > 0).mean())))
    for kind in ("lag", "static", "window"):
        stage("E5-P" + ("" if kind == "lag" else f"-{kind}"), S.product_ridge(kit, y, 1, base, kind), kind == "lag")
    stage("E7-1", S.structured(kit, y, 1, base), True)
    if full:
        post, mode, _ = S.hierarchy(kit, y, 1, base)
        stage("E7-1-hier", post, True)
        stage("E7-1-mode", mode)
        everything = lambda v: S.FAMILIES  # noqa: E731
        stage("E6-M", S.mains(kit, y, 1, base, everything))
        stage("E6-M-net", S.network(kit, y, 1, base, "nam", everything))
        stage("E6-P", S.network(kit, y, 1, base, "lowrank"))
        stage("E6-P-gate", S.network(kit, y, 1, base, "gated"))
    return rows


def old_labels(kit: S.Kit) -> tuple[np.ndarray, np.ndarray, list[tuple]]:
    """The exact labels of the HR-CHIN synthetic test (its snapshot, seed and noise), placed on the same dates."""
    # REQ: RB-SPEC-§7 (compare with 86% / 13.9% / 14.7% on the same signal, seed, dates and metric)
    from src.tchin.hr import synthetic as hs
    from src.tchin.hr.features import Designs
    from src.tchin.ra import run as rr

    cfg = yaml.safe_load(hs.CONFIG.read_text(encoding="utf-8"))
    rc = rr.load_config(Path(cfg["inputs"]))
    ctx = rr.context(rc)
    sr, truth = hs.make_series(Designs(rr.make_inputs(ctx, rc, "cpu"), cfg), cfg)
    dates, d = pd.DatetimeIndex(ctx.dates), kit.d
    names = ["linear5", "nvda_x_fx", "regime_sign", "regime_centered", "nonlinear_lag", "off_window_pair"]
    put = lambda x: pd.Series(x, index=dates[: len(x)]).reindex(d.dates).to_numpy()  # noqa: E731
    keys = [f"{k}|0.03|iid" for k in names]
    return (np.stack([put(sr.y[sr.keys.index(k)]) for k in keys]), np.stack([put(truth[k]) for k in keys]), [(f"HR {k}", 0.03, "normal") for k in names])


def main() -> int:
    t0, d = time.perf_counter(), S.load()
    kit, c = S.Kit(d), d.cfg["synthetic"]
    sig, noise = signals(kit), noises(d, np.random.default_rng(d.cfg["seed"]))
    live, rows = np.isfinite(d.y["CC"]), []
    main_cases = [("null", 0.0, k) for k in noise] + [(k, c["gate_rho"], "normal") for k in sig]
    rest = [(k, r, "normal") for r in c["rho"] if r != c["gate_rho"] for k in sig] + [(k, c["gate_rho"], q) for k in sig for q in noise if q != "normal"]
    for cases, full in ((main_cases, True), (rest, False)):
        s = np.stack([np.sqrt(r) * sig[k] if r else np.zeros(d.n) for k, r, _ in cases])
        y = np.stack([np.where(live, a + np.sqrt(1 - r) * noise[q], np.nan) for a, (_, r, q) in zip(s, cases, strict=True)])
        rows += run(kit, y, s, cases, full)
        print("done", len(cases), round(time.perf_counter() - t0), flush=True)
    y, s, cases = old_labels(kit)
    rows += run(kit, y, np.nan_to_num(s), cases, True)
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "results.csv", index=False)
    g = gates(t, d.cfg)
    mf.write_json(OUT / "manifest.json", {"written_at": mf.utc_now(), "config": d.cfg, "snapshot_sha256": d.sha256, "gates": g, "planted": PLANTED,
                                          "seconds": time.perf_counter() - t0, "environment": mf.environment(), **mf.git_info()})
    pd.set_option("display.width", 300, "display.max_rows", 500, "display.max_columns", 40)
    five = t[t["windows"] == "five"]
    print(five[five["rho"] == 0.03].pivot_table(index=["series", "noise"], columns="model", values="recovery").round(2).to_string())
    print((five[five["rho"] == 0].pivot_table(index="noise", columns="model", values="r2") * 100).round(3).to_string())
    print(json.dumps(g, indent=1), round(time.perf_counter() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
