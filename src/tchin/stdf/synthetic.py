"""Planted signals on the real inputs (STDF-SPEC §9.2).

    python -m src.tchin.stdf.synthetic [--gates]

Y = sqrt(rho) S(X) + sqrt(1 - rho) noise. S is standardized on days before the first test window and is used for scoring
only; every model is fitted on the synthetic label.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.hr.core import Setting
from src.tchin.hr.panel import Work, levels
from src.tchin.ra.shortcuts import SECTOR
from src.tchin.stdf import models as M
from src.tchin.stdf import panel as P
from src.tchin.stdf.data import Data, basis, lag_inputs, load, next_us, seen
from src.tchin.train import manifest as mf

OUT = Path("experiments/stdf_net_synthetic")


def lagged(x: np.ndarray, a: int, b: int) -> np.ndarray:
    w = np.zeros(b + 1)
    w[a:] = 1.0
    return lag_inputs(x[:, None], w[None])[:, 0, 0]


def unit(x: np.ndarray, first: int) -> np.ndarray:
    lo, hi = np.nanquantile(x[119:first], [0.005, 0.995])
    x = np.clip(x, lo, hi)
    return np.nan_to_num((x - np.nanmean(x[119:first])) / np.nanstd(x[119:first]))


def signals(d: Data) -> dict[str, np.ndarray]:
    z = {c: unit(d.x["close"][:, i], d.first_test) for i, c in enumerate(d.names["close"])}
    t, u = np.arange(d.n), lambda x: unit(x, d.first_test)
    flip = np.where((t // 750) % 2 == 0, 1.0, -1.0)
    return {"stationary": u(z["ret_5d"] + z["sector_1d"]),
            "drift_piece": flip * z["ret_5d"],
            "drift_smooth": np.sqrt(2) * np.sin(2 * np.pi * t / 2500) * z["ret_5d"],
            "lag_basis": u(u(lagged(d.series["nvda"], 2, 5)) - u(lagged(d.series["hynix"], 6, 20))),
            "lag_delay": u(lagged(d.series["usd_krw"], 3, 3))}


def exact_lags(d: Data, y: np.ndarray) -> M.Family:
    """Control of the lag basis: every lag 0..20 of all series on its own, the same ridge."""
    b = np.eye(21)
    x = np.column_stack([d.x["close"], M.lag_matrix(d, list(d.series), b)])
    a = d.cfg["ridge_grid"]
    return M.Family("exact-lags", M.walk(d, y, 1, [(x, M.ridge_solver(a))]), [Setting("exact", "ridge", q, size=(x.shape[1], 1, 0, -q)) for q in a],
                    M._default(a, d.cfg["fixed_alpha"]))


def score(d: Data, y: np.ndarray, mu: np.ndarray, lvl: np.ndarray, truth: np.ndarray, fam: str, series: str, rho: float, noise: str,
          lam=np.nan) -> list[dict]:
    rows, c = [], d.cfg["synthetic"]
    for name, windows in (("five", c["windows"]), ("all17", range(17))):
        at = np.concatenate([np.arange(d.first_test + 250 * k, min(d.first_test + 250 * (k + 1), d.n)) for k in windows])
        at = at[np.isfinite(y[at])]
        r2 = lambda q: 1 - ((y[at] - q[at]) ** 2).sum() / ((y[at] - lvl[at]) ** 2).sum()  # noqa: E731, B023
        o = r2(truth)
        rows.append({"series": series, "rho": rho, "noise": noise, "model": fam, "windows": name, "r2": r2(mu), "r2_oracle": o,
                     "recovery": r2(mu) / o if o >= c["oracle_floor"] else np.nan, "lam": lam,
                     "bias": (mu - lvl)[at].mean(), "amplitude": (mu - lvl)[at].std()})
    return rows


def known(d: Data, y: np.ndarray, s: np.ndarray, truth: np.ndarray, series: str, rho: float, noise: str) -> list[dict]:
    """Ridge on the planted signal itself: what is lost by estimation alone."""
    lvl = M.level(d, y, 1)
    st = M.finish(d, M.ridge(d, s, y, 1, "known"), y, 1, lvl, lvl)
    return score(d, y, st.served[0], lvl, truth, "known", series, rho, noise, float((st.lam[0, -17:] > 0).mean()))


def single(d: Data, rng: np.random.Generator) -> list[dict]:
    live, rows = np.isfinite(d.y["CC"]), []
    draw = {"normal": rng.standard_normal(d.n), "t4": rng.standard_t(4, d.n) / np.sqrt(2)}
    sig = signals(d)
    cases = [("null", 0 * sig["stationary"], 0.0, k) for k in draw] + [
        (k, s, r, q) for k, s in sig.items() for r in d.cfg["synthetic"]["rho"] for q in draw if q == "normal" or r == 0.03]
    for name, s, rho, noise in cases:
        y = np.where(live, np.sqrt(rho) * s + np.sqrt(1 - rho) * draw[noise], np.nan)
        lvl = M.level(d, y, 1)
        fams = list(M.drift(d, y, 1, d.x["close"]).values()) + [M.fixed_lag(d, y, 1), M.smooth_lag(d, y, 1), M.low_rank_lag(d, y, 1), exact_lags(d, y)]
        if rho:
            fams.append(M.ridge(d, s[:, None], y, 1, "known"))  # REQ: STDF-SPEC-§9.2 (ridge on the known signal, fitted to the synthetic label)
        for f in fams:
            st = M.finish(d, f, y, 1, lvl, lvl)
            rows += score(d, y, st.served[0], lvl, np.sqrt(rho) * s, f.name, name, rho, noise, float((st.lam[0, -17:] > 0).mean()))
        rows += score(d, y, M.r0(d, d.x["close"], y, 1), lvl, np.sqrt(rho) * s, "R0", name, rho, noise)
        print(name, rho, noise, flush=True)
    return rows


def session(d: Data, rng: np.random.Generator) -> list[dict]:
    """N follows the overnight US information of day t, D the opposite sign plus its own signal; and a D that follows the
    US session that closes after the KRX close, which only the preopen cutoff can see."""
    # REQ: STDF-SPEC-§9.2 (Session)
    rows, x = [], d.x["close"]
    z = {c: unit(x[:, i], d.first_test) for i, c in enumerate(d.names["close"])}
    s_n, s_d = z["sector_1d"], unit(-z["sector_1d"] + z["ret_5d"], d.first_test)
    late = unit(next_us(seen(d.frame, SECTOR)), d.first_test)
    e1, e2 = rng.standard_normal((2, d.n))
    live = np.isfinite(d.y["N"]) & np.isfinite(d.y["D"])
    for rho in (0.0, *d.cfg["synthetic"]["rho"]):
        a, b = np.sqrt(rho), np.sqrt(1 - rho)
        y = {"N": a * s_n + b * e1, "D": a * s_d + b * e2, "late": a * late + b * e2}
        y = {k: np.where(live, v, np.nan) for k, v in y.items()}
        y["CC"] = y["N"] + y["D"]
        truth = {"N": a * s_n, "D": a * s_d, "late": a * late, "CC": a * (s_n + s_d)}
        mu = {k: M.r0(d, x, y[k], 1) for k in ("N", "D", "CC")}
        for k in ("N", "D"):
            rows += score(d, y[k], mu[k], M.level(d, y[k], 1), truth[k], f"C1-{k}", "session_" + k if rho else "null_" + k, rho, "normal")
            if rho:
                rows += known(d, y[k], (s_n if k == "N" else s_d)[:, None], truth[k], "session_" + k, rho, "normal")
        lvl = M.level(d, y["CC"], 1)
        rows += score(d, y["CC"], mu["CC"], lvl, truth["CC"], "C0", "session" if rho else "null", rho, "normal")
        rows += score(d, y["CC"], mu["N"] + mu["D"], lvl, truth["CC"], "SUM", "session" if rho else "null", rho, "normal")
        for k, q in (("C1-D", "close"), ("P1-D", "preopen")):
            rows += score(d, y["late"], M.r0(d, d.x[q], y["late"], 1), M.level(d, y["late"], 1), truth["late"], k, "late_us" if rho else "null_late", rho, "normal")
    return rows


def panel(d: Data, rng: np.random.Generator) -> list[dict]:
    """One factor with known loadings plus stock residuals; half of the variance is shared by all stocks of a day."""
    # REQ: STDF-SPEC-§9.2 (Factor, Null with a shared shock)
    size = d.cfg["panel"]["primary_size"]
    p = P.load(d, size)
    wk, A = Work(p, None, size, d.cfg), len(p.symbols)
    z0, col = wk.z(d.first_test), {c: i for i, c in enumerate(p.names)}
    fit = wk.member.copy()
    fit[:, d.first_test:] = False
    u = lambda q: (q - q[fit].mean()) / q[fit].std()  # noqa: E731
    s_f = unit(d.x["close"][:, col["market_5d"]], d.first_test)
    load_ = rng.uniform(0.7, 1.3, A)[:, None]
    common, own = u(z0[:, :, col["ret_5d"]]), u(rng.standard_normal(A)[:, None] * z0[:, :, col["ret_20d"]])
    e_f, e_i = rng.standard_normal(d.n), rng.standard_normal((A, d.n))
    live, rows, h = np.isfinite(p.y["CC"]), [], 1
    for name, rho in (("null", 0.0), *((k, r) for k in ("factor", "factor_own") for r in d.cfg["synthetic"]["rho"])):
        s_i = common if name != "factor_own" else np.sqrt(0.5) * (common + own)
        a, b = np.sqrt(rho / 2), np.sqrt((1 - rho) / 2)
        truth = a * (load_ * s_f + s_i)
        y = np.where(live, truth + b * (load_ * e_f + e_i), np.nan)
        lvl = levels(y, h, d.hr)
        fac = P.factors(p, wk.member, y, "loo")
        z_f = P.factor_inputs(d, fac[0])
        if rho:
            rows += known(d, y[0], np.column_stack([s_f, s_i[0]]), truth[0], name, rho, "shared")
        for kind in ("direct", "direct-partial", "F0", "F1"):
            r = P.walk(d, wk, y, h, kind, None if kind.startswith("direct") else fac, z_f)
            st = M.finish(d, M.Family(kind, r["c"][:, 0].astype(float), r["settings"], 0), y[0], h, lvl[0], lvl[0])
            rows += score(d, y[0], st.served[0], lvl[0], truth[0], kind, name + ("_panel" if name == "null" else ""), rho, "shared", float((st.lam[0, -17:] > 0).mean()))
            g = P.finish(d, wk, r["c"], r["settings"], y, h, lvl)
            see = g["see"].copy()
            see[:, : d.first_test] = False
            sse = lambda q: P.day_mean((y - q) ** 2, see)[d.first_test:]  # noqa: E731, B023
            m, base, o = (np.nansum(sse(q)) for q in (g["mu"], lvl, truth))
            rows.append({"series": name + "_members", "rho": rho, "noise": "shared", "model": kind, "windows": "all17", "r2": 1 - m / base,
                         "r2_oracle": 1 - o / base, "recovery": (base - m) / (base - o) if rho else np.nan, "lam": float((g["lam"][-17:] > 0).mean())})
        print(name, rho, flush=True)
    return rows


def projection(d: Data) -> dict[str, float]:
    """Oracle projection: how much of each planted lag signal the fixed basis can express (no noise, no label)."""
    # REQ: STDF-SPEC-§5.1
    x = np.column_stack([d.x["close"], M.lag_matrix(d, list(d.series), basis(d.cfg["lag"]["bins"]))])
    z = np.column_stack([np.ones(d.n), M.standardize(x, slice(119, d.first_test))])[119:d.first_test]
    out = {}
    for k, s in signals(d).items():
        s = s[119:d.first_test]
        out[k] = float(1 - (s - z @ np.linalg.lstsq(z, s, rcond=None)[0]).var() / s.var())
    return out


def gates(t: pd.DataFrame, cfg: dict) -> dict:
    c, out = cfg["synthetic"], {}
    five = t[(t["windows"] == "five") & t["noise"].isin(["normal", "shared"])]
    for module, judged in c["gates"].items():
        models = {m for m, _ in judged}
        rec = {f"{m} {s}": float(five[(five["model"] == m) & (five["series"] == s) & (five["rho"] == c["gate_rho"])]["recovery"].iloc[0]) for m, s in judged}
        null = five[five["model"].isin(models) & (five["rho"] == 0)]["r2"].tolist()
        out[module] = {"recovery": rec, "null_r2": null,
                       "passes": bool(all(v >= c["gate_recovery"] for v in rec.values()) and min(null) >= c["null_floor"])}
    return out


def main() -> int:
    t0, d = time.perf_counter(), load()
    if "--gates" in sys.argv:  # judge the saved results again; nothing is fitted
        old = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
        old |= {"config": d.cfg, "gates": gates(pd.read_csv(OUT / "results.csv"), d.cfg), "gates_written_at": mf.utc_now()}
        mf.write_json(OUT / "manifest.json", old)
        print(json.dumps(old["gates"], indent=1))
        return 0
    rng = [np.random.default_rng([d.cfg["seed"], k]) for k in range(3)]  # separate noise streams of the one seed
    t = pd.DataFrame([*single(d, rng[0]), *session(d, rng[1]), *panel(d, rng[2])])
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "results.csv", index=False)
    g = gates(t, d.cfg)
    mf.write_json(OUT / "manifest.json", {"written_at": mf.utc_now(), "config": d.cfg, "snapshot_sha256": d.sha256, "gates": g,
                                          "basis_projection_r2": projection(d), "seconds": time.perf_counter() - t0,
                                          "environment": mf.environment(), **mf.git_info()})
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 30)
    print(t[(t["windows"] == "five") & (t["rho"] == 0.03)].pivot_table(index=["series", "noise"], columns="model", values="recovery").round(2).to_string())
    print(json.dumps(g, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
