"""Scores of GL-CHIN on the own return of Samsung; called by ``run3``. Judgement and money rules: configs/gl_chin3.yaml."""
# REQ: SPEC-§8.1-06, SPEC-§8.1-07, SPEC-§8.1-08, SPEC-§8.1-09, SPEC-§8.1-12, PAPER-§7.2-05
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.evaluation import portfolio as pf
from src.tchin.evaluation.backtest import load_prices
from src.tchin.evaluation.bootstrap import block_bootstrap_ci, hac_mean_test
from src.tchin.gl import run as g1
from src.tchin.gl import run3 as r3
from src.tchin.hr.band import market, run
from src.tchin.hr.trade_precision import measure
from src.tchin.train import manifest as mf

R0_FILE = Path("experiments/ra_tchin_g22/predictions.parquet")
PAIRS = {"many_stocks": ("G", "L"), "own_adaptation": ("GL", "G"), "sector": ("GSL", "GL"), "chin_ridge": ("GSL", "ridge"), "chin_lgbm": ("GSL", "lgbm"),
         "use_r0": ("GSL", "R0"), "use_past_mean": ("GSL", "past_mean"), "check_r0": ("GSL_check", "R0"), "check_past_mean": ("GSL_check", "past_mean")}


def score(y: np.ndarray, f: np.ndarray, base: np.ndarray, half: np.ndarray) -> dict:
    """R2 against ``base``; precision with the share that is right without a forecast. ``half``: days of windows 0-7."""
    r2 = lambda q: float(1 - ((y - f)[q] ** 2).sum() / ((y - base)[q] ** 2).sum())  # noqa: E731
    up, down, every = f > 0, f < 0, np.ones(len(y), bool)
    share = lambda a: float(a.mean()) if len(a) else np.nan  # noqa: E731
    return {"n": len(y), "r2": r2(every), "r2_first8": r2(half), "r2_last9": r2(~half), "rmse": float(np.sqrt(((y - f) ** 2).mean())), "mae": float(np.abs(y - f).mean()),
            "up_calls": int(up.sum()), "up_precision": share(y[up] > 0), "up_share": share(y > 0), "down_calls": int(down.sum()), "down_precision": share(y[down] < 0),
            "down_share": share(y < 0), "correlation": float(np.corrcoef(y, f)[0, 1]) if np.ptp(f) > 0 else np.nan}


def judge(t: pd.DataFrame, q: pd.DataFrame, judged: list[int], model: str, key: str) -> dict:
    """``t`` scores by (model, h), ``q`` paired differences by (question, h). Holm rejects something iff the 1 - 0.05/k interval does."""
    ok = [h for h in judged if t.loc[(model, h), "r2"] > 0 and t.loc[(model, h), "r2"] > t.loc[("R0", h), "r2"]
          and all(t.loc[(model, h), c] > t.loc[("R0", h), c] for c in ("r2_first8", "r2_last9"))]
    sure = [h for h in ok if q.loc[(key, h), "holm_hi"] < 0]
    return {"horizons": ok, "candidate": len(ok) >= 2, "significant": sure, "development_pass": len(ok) >= 2 and bool(sure)}


def report(u: r3.Setup, F: dict, logs: dict) -> dict:
    d, s, c = u.d, u.d.store, u.c
    first, n = u.base["window"]["first_test"], len(d.dates)
    split = first + 8 * u.base["window"]["step"]
    p = pd.read_parquet(R0_FILE)
    p = p[p["model_id"] == "R0"]
    at = np.flatnonzero(u.samsung & (s.day >= first))
    day, level = s.day[at], {}
    rows, diff, series = [], [], []
    for j, h in enumerate(u.hs):
        mu = {m: u.mean[at, j] + u.unit[at, j] * F[m][at, j] for m in F} | {"past_mean": u.mean[at, j]}
        y, r0 = u.y[at, j], p[p["horizon"] == h].set_index("origin").reindex(d.dates[day])
        known = len(p[p["horizon"] == h]) > 0
        base = r0["m_hist"].to_numpy(float) if known else u.mean[at, j]
        if known:
            mu["R0"] = r0["mu_calibrated"].to_numpy(float)
            both = np.isfinite(r0["y_true"].to_numpy(float)) & np.isfinite(y)
            np.testing.assert_allclose(y[both], r0["y_true"].to_numpy(float)[both], atol=1e-5)
        ok = np.isfinite(y) & np.isfinite(base) & np.all([np.isfinite(v) for v in mu.values()], axis=0)
        level[h] = mu
        for m, v in mu.items():
            rows.append({"model": m, "h": h, **score(y[ok], v[ok], base[ok], day[ok] < split)})
        block, k = max(20, h), len(c["target"]["judged"])
        for name, (a, b) in PAIRS.items():
            if a in mu and b in mu:
                e = ((y - mu[a]) ** 2 - (y - mu[b]) ** 2)[ok] / ((y - base)[ok] ** 2).mean()  # minus the gain in R2
                lo, hi = block_bootstrap_ci(e, block)
                diff.append({"question": name, "model": a, "against": b, "h": h, "r2_gain": -e.mean(), "gain_lo": -hi, "gain_hi": -lo,
                             "holm_hi": block_bootstrap_ci(e, block, alpha=0.05 / k)[1], "p_hac": hac_mean_test(e, h=h)["p_value"]})
        series.append(pd.DataFrame({"date": d.dates[day[ok]], "h": h, "y": y[ok], "base": base[ok], **{m: v[ok] for m, v in mu.items()}}))
    t, q = pd.DataFrame(rows), pd.DataFrame(diff)
    ti, qi = t.set_index(["model", "h"]), q.set_index(["question", "h"])
    verdict = {"GSL": judge(ti, qi, c["target"]["judged"], "GSL", "use_r0"), "GSL_check": judge(ti, qi, c["target"]["judged"], "GSL_check", "check_r0")}

    # money, apart from the forecasts: the fixed rule on the 1-day forecast
    px = load_prices(Path("data/clean/s0_v4"), c["locked_from"].isoformat()).reindex(d.dates).iloc[first:]
    m, fill, y1 = market(px), px["open"].bfill().shift(-1).to_numpy(), np.full(n - first, np.nan)
    y1[day - first] = u.y[at, 0]
    cash = []
    has_r0 = np.isfinite(level[1]["R0"])
    for name, v in level[1].items():
        f = np.full(n - first, np.nan)
        f[day - first] = np.where(has_r0, v, np.nan)  # the same days for every model
        pos = pf.positions(f, 0.003)
        b, e = pf.events(pos)
        up, down = f > 0.003, f < -0.003
        cash.append({"model": name, "buys": len(b), "sells": len(e), "final_krw": pf.START_CAPITAL * run(m, pos, 0.0015)["equity"][-1], "held_share": pos.mean(),
                     "buy_signal_days": int(up.sum()), "buy_signal_precision": float((y1[up] > 0).mean()) if up.any() else np.nan,
                     "sell_signal_days": int(down.sum()), "sell_signal_precision": float((y1[down] < 0).mean()) if down.any() else np.nan, **measure(pos, y1, fill, 0.0015)})
    cash.append({"model": "hold", "final_krw": pf.START_CAPITAL * run(m, np.ones(n - first), 0.0015)["equity"][-1]})
    cash = pd.DataFrame(cash)
    won = cash.set_index("model")["final_krw"]
    verdict["money"] = {k: bool(won[k] > won["R0"]) for k in ("GSL", "GSL_check")}

    # secondary: order of the 99 stocks by their own-return forecast
    ic = []
    for j, h in enumerate(u.hs):
        r = np.flatnonzero(u.members & (s.day >= first))
        y = d.grid(r, u.y[r, j])
        for k in ("G", "ridge", "lgbm"):
            v = d.grid(r, (u.mean[r, j] + u.unit[r, j] * F[k][r, j]))
            ic.append({"model": k, "h": h, "rank_ic": float(np.nanmean(g1.daily_ic(v, y)))})
    out = r3.OUT
    for name, table in {"scores": t, "questions": q, "money": cash, "rank_ic": pd.DataFrame(ic)}.items():
        table.to_csv(out / f"{name}.csv", index=False)
    pd.concat(series).to_parquet(out / "artifacts" / "predictions.parquet", index=False)
    mf.write_json(out / "manifest.json", {"verdict": verdict, "logs": logs, "sector_stocks_a_year": count(u, u.sector), "r0_sha256": mf.sha256_file(R0_FILE), **r3.stamp(c, u.base)})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    print(t.round(4).to_string(index=False), "\n", q.round(4).to_string(index=False), "\n", cash.round(4).to_string(index=False), "\n", pd.DataFrame(ic).round(4).to_string(index=False), "\n", verdict)
    return verdict


def count(u: r3.Setup, rows: np.ndarray) -> dict:
    s, years = u.d.store, u.d.dates.year.to_numpy()
    return {int(y): int(len(np.unique(s.stock[rows & (years[s.day] == y)]))) for y in np.unique(years)}
