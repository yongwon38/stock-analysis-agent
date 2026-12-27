"""GL-CHIN, first test: a CHIN for many stocks against a ridge, LightGBM and main effects only on the same stocks.

    python -m src.tchin.gl.run --time        draw 99, last window: seconds and training length, nothing scored
    python -m src.tchin.gl.run --synthetic   planted signals, two gates
    python -m src.tchin.gl.run               realized returns; refuses to start before the synthetic gates hold

Rules: configs/gl_chin.yaml. Research evaluation, not an order path. Finished windows are kept and skipped on a restart.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.tchin.evaluation import portfolio as pf
from src.tchin.evaluation.bootstrap import block_bootstrap_ci, hac_mean_test
from src.tchin.gl.data import Data, load, own_target, relative_target, trailing
from src.tchin.hr import pick
from src.tchin.hr.panel import pooled
from src.tchin.hr.relative import weights
from src.tchin.models.baselines.base import WINSOR_Q_HI, WINSOR_Q_LO, prepare_X
from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/gl_chin.yaml"), Path("experiments/gl_chin")
MODELS = ("ridge", "lgbm", "chin_main", "chin")


# ------------------------------------------------------------------ rows


def label_masks(n: int, start: int, search: int, purges) -> dict[str, np.ndarray]:
    """[n, H] days whose label may be fitted, searched and refitted for the window that starts on day ``start``."""
    # REQ: SPEC-§8.1-01, SPEC-§8.1-02 (the label of day d ends on day d + purge, which must lie before the next segment)
    end = np.arange(n)[:, None] + np.asarray(purges)
    first = start - search
    return {"fit": end < first, "search": (np.arange(n)[:, None] >= first) & (end < start), "refit": end < start}


def members(d: Data, cfg: dict) -> np.ndarray:
    s = d.store
    full = np.arange(len(s.day)) - s.start[s.stock] >= cfg["inputs"]["lookback"] - 1
    return (s.rank_train <= cfg["universe"]["size"]) & full & ~np.isin(np.array(s.symbols)[s.stock], cfg["exclude"])


def day_weight(day: np.ndarray, n: int) -> np.ndarray:
    return 1 / np.bincount(day, minlength=n)[day]


# ------------------------------------------------------------------ models


class Table:
    """Trailing means of the same columns, for the ridge and LightGBM."""

    def __init__(self, d: Data, cfg: dict):
        s, v = d.store, d.layout.is_value
        own, k = [c for c, q in zip(s.own.columns, v, strict=False) if q], cfg["inputs"]["tabular_windows"]
        self.own = trailing(s.own[own].to_numpy(float), s.start, k)
        self.day = trailing(d.day_x.to_numpy(float), np.array([0, len(d.dates)]), k)
        self.d = d

    def take(self, rows: np.ndarray) -> np.ndarray:
        return np.column_stack([self.own[rows], self.day[self.d.store.day[rows]]])

    @staticmethod
    def scaler(x: np.ndarray):
        # REQ: SPEC-§1.2-06 (bounds, mean and sd from training rows)
        lo, hi = np.nanquantile(x[:: max(1, len(x) // 100000)], [WINSOR_Q_LO, WINSOR_Q_HI], axis=0)
        c = np.clip(x, lo, hi)
        m, sd = np.nanmean(c, 0), np.nanstd(c, 0)
        sd = np.where(sd > 1e-8, sd, np.inf)
        return lambda a: np.nan_to_num((np.clip(a, lo, hi) - m) / sd).astype(np.float32)


def ridge(tab: Table, y: np.ndarray, use: np.ndarray, masks: dict, new: np.ndarray, cfg: dict) -> tuple[np.ndarray, list]:
    s, n, out, log = tab.d.store, len(tab.d.dates), np.empty((len(new), y.shape[1])), []
    for h in range(y.shape[1]):
        ok = use & np.isfinite(y[:, h])

        def fit(at, alphas):
            x = tab.take(at)
            z, w, mean = tab.scaler(x), day_weight(s.day[at], n), y[at, h]
            m = np.average(mean, weights=w)
            return z, m, pooled(z(x).astype(float), mean - m, w, alphas)

        a, b, c = (np.flatnonzero(ok & masks[k][s.day, h]) for k in ("fit", "search", "refit"))
        z, m, B = fit(a, cfg["alphas"])
        loss = np.average((y[b, h][:, None] - m - z(tab.take(b)) @ B.T) ** 2, axis=0, weights=day_weight(s.day[b], n))
        alpha = cfg["alphas"][int(loss.argmin())]
        z, m, B = fit(c, [alpha])
        out[:, h] = m + z(tab.take(new)) @ B[0]
        log.append(alpha)
    return out, log


def boosted(tab: Table, y: np.ndarray, use: np.ndarray, masks: dict, new: np.ndarray, params: dict, seed: int) -> np.ndarray:
    import lightgbm as lgb

    s, n, out = tab.d.store, len(tab.d.dates), np.empty((len(new), y.shape[1]))
    for h in range(y.shape[1]):
        at = np.flatnonzero(use & np.isfinite(y[:, h]) & masks["refit"][s.day, h])
        w = day_weight(s.day[at], n)
        g = lgb.LGBMRegressor(**params, random_state=seed, n_jobs=16, deterministic=True, force_row_wise=True, verbosity=-1)
        out[:, h] = g.fit(tab.take(at), y[at, h], sample_weight=w / w.mean()).predict(tab.take(new))
    return out


def chin(d: Data, y: np.ndarray, masks: dict, start: int, end: int, pairs: bool, cfg: dict, device) -> tuple[np.ndarray, np.ndarray, dict]:
    """(store rows, forecasts [rows, H], log) for the days from ``start`` on: members and the excluded target."""
    from src.tchin.train.fit_panel import fit_panel

    s, first = dataclasses.replace(d.store, y=y), start - cfg["window"]["search"]
    par = {**cfg["chin"], "lookback": cfg["inputs"]["lookback"], "seed": cfg["seed"], "pairs": pairs, "panel_n": cfg["universe"]["size"]}
    miss, kw = d.day_x.isna().to_numpy(), {"common": True, "exclude": tuple(cfg["exclude"])}
    x = lambda stop: prepare_X(d.day_x, d.day_x.index[:stop], list(d.day_x.columns)).to_numpy(np.float32)  # noqa: E731
    a = fit_panel(s, x(first), miss, d.layout, masks["fit"], masks["search"], first, start, par, device, **kw)
    steps, curve = a.best_step, a.val_curve
    log = {"best_step": steps, "steps_run": a.steps_run, "stopped": a.stopped_early,
           "gain": [1 - min(c[h] for c in curve) / curve[0][h] for h in range(y.shape[1])]}
    del a
    b = fit_panel(s, x(start), miss, d.layout, masks["refit"], None, start, end, par, device, steps, **kw)
    at = np.flatnonzero(d.store.day[b.row] >= start)
    return b.row[at], b.forecast(at)[0], log


def window(d: Data, tab: Table, y: np.ndarray, purges, k: int, cfg: dict, names, device) -> tuple[dict, dict]:
    """{model: [N rows, H]} filled on the days of window k, and a log."""
    w, n = cfg["window"], len(d.dates)
    start = w["first_test"] + k * w["step"]
    end = min(start + w["step"], n)
    masks, use, s = label_masks(n, start, w["search"], purges), members(d, cfg), d.store
    full = np.arange(len(s.day)) - s.start[s.stock] >= cfg["inputs"]["lookback"] - 1
    new = np.flatnonzero((s.day >= start) & (s.day < end) & (use | (full & (s.stock == s.target))))
    out, log = {}, {}
    for m in names:
        t = time.perf_counter()
        f = np.full(y.shape, np.nan)
        if m == "ridge":
            f[new], log[m] = ridge(tab, y, use, masks, new, cfg["models"]["ridge"])
        elif m == "lgbm":
            f[new] = boosted(tab, y, use, masks, new, cfg["models"]["lgbm"], cfg["seed"])
        else:
            rows, v, log[m] = chin(d, y, masks, start, end, cfg["models"][m]["pairs"], cfg, device)
            f[rows] = v
        out[m], log[f"{m}_seconds"] = f, time.perf_counter() - t
    return out, log


# ------------------------------------------------------------------ planted signals


def planted(d: Data, y_live: np.ndarray, signal: str, draw: int, syn: dict) -> tuple[np.ndarray, np.ndarray]:
    """(y, planted part) [n, S] on the days and stocks of the relative target."""
    rng, (n, S) = np.random.default_rng([draw, 2027]), y_live.shape
    ok = np.isfinite(y_live)
    k = ok.sum(1, keepdims=True).clip(1)

    def unit(a):
        a = np.where(ok, np.nan_to_num(a), np.nan)
        a = a - np.nansum(a, 1, keepdims=True) / k
        return a / np.sqrt(np.nanmean(a ** 2))

    eps = np.sqrt(0.8) * rng.standard_normal((n + 20, S)) + np.sqrt(0.2 / 5) * rng.standard_normal((n + 20, 5)) @ rng.standard_normal((5, S))
    c = np.cumsum(eps, 0)
    noise = unit(c[20:] - c[:-20])  # day t: the sum over t+1 .. t+20
    if signal == "none":
        return noise, np.where(ok, 0.0, np.nan)
    z = lambda a: np.clip((a - np.nanmean(a)) / np.nanstd(a), -3, 3)  # noqa: E731
    own = d.grid(np.arange(len(d.store.day)), trailing(d.store.own[["kr_005930_close__ret"]].to_numpy(float), d.store.start, [5])[:, 0])
    own = z(np.where(ok, own, np.nan))
    fx = z(trailing(d.day_x[["fx_usd_krw_close__ret"]].to_numpy(float), np.array([0, n]), [5]).astype(float))
    s = np.sqrt(syn["rho"]) * unit(own if signal == "main" else own * fx)
    return s + np.sqrt(1 - syn["rho"]) * noise, s


def synthetic(d: Data, tab: Table, cfg: dict, device) -> dict:
    syn, live = cfg["synthetic"], relative_target(d, cfg["targets"]["relative"]["clip"], cfg["exclude"])
    rows, logs = [], {}
    for draw in syn["draws"]:
        for signal in syn["signals"]:
            y, s = planted(d, live, signal, draw, syn)
            for k in syn["windows"]:
                f, log = window(d, tab, d.rows(y)[:, None], [cfg["targets"]["relative"]["purge"]], k, cfg, MODELS, device)
                logs[f"{draw}/{signal}/{k}"] = log
                for m, v in f.items():
                    g = d.grid(np.arange(len(v)), v[:, 0])
                    ok = np.isfinite(g) & np.isfinite(y)
                    rows.append({"draw": draw, "signal": signal, "window": k, "model": m, "n": int(ok.sum()), "miss": ((s - g)[ok] ** 2).sum(),
                                 "s2": (s[ok] ** 2).sum(), "f2": (g[ok] ** 2).sum(), "y2": (y[ok] ** 2).sum()})
                print(draw, signal, k, {m: round(log[f"{m}_seconds"], 1) for m in MODELS}, log["chin"], flush=True)
    t = pd.DataFrame(rows)
    q = t.groupby(["model", "signal"])[["miss", "s2", "f2", "y2"]].sum()
    q["recovery"] = np.where(q["s2"] > 0, 1 - q["miss"] / q["s2"].where(q["s2"] > 0), np.nan)
    q["size"] = q["f2"] / q["y2"]
    gates = {"pair_recovery": bool(q.loc[("chin", "pair"), "recovery"] >= syn["gate_pair_recovery"]),
             "quiet": bool(q.loc[("chin", "none"), "size"] <= syn["gate_quiet"])}
    verdict = gates | {"passes": all(gates.values())}
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "synthetic_windows.csv", index=False)
    q.to_csv(OUT / "synthetic.csv")
    mf.write_json(OUT / "synthetic.json", {"verdict": verdict, "logs": logs, **stamp(cfg)})
    print(q[["recovery", "size"]].round(5).to_string(), "\n", verdict)
    return verdict


# ------------------------------------------------------------------ realized returns


def daily_ic(score: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rank correlation of every day; a day of equal forecasts is 0, a day without five labels NaN."""
    out = np.full(len(y), np.nan)
    for t in range(len(y)):
        ok = np.isfinite(score[t]) & np.isfinite(y[t])
        if ok.sum() >= 5:
            a, b = stats.rankdata(score[t, ok]), stats.rankdata(y[t, ok])
            out[t] = 0.0 if np.ptp(a) == 0 or np.ptp(b) == 0 else np.corrcoef(a, b)[0, 1]
    return out


def judge(ic: dict[str, np.ndarray], half: int) -> dict:
    d = ic["chin"] - ic["ridge"]
    lo, hi = block_bootstrap_ci(d, 20)
    mean = {k: float(np.nanmean(v)) for k, v in ic.items()}
    gates = {"over_ridge": bool(lo > 0), "over_others": bool(mean["chin"] > max(mean["lgbm"], mean["chin_main"])),
             "both_halves": bool(np.nanmean(d[:half]) > 0 and np.nanmean(d[half:]) > 0)}
    return gates | {"passes": all(gates.values()), "difference": float(np.nanmean(d)), "interval": [lo, hi],
                    "first8": float(np.nanmean(d[:half])), "last9": float(np.nanmean(d[half:]))}


def money(d: Data, F: dict[str, np.ndarray], first: int, cfg: dict) -> pd.DataFrame:
    p, S = cfg["money"], [d.market.symbols.index(q) for q in cfg["exclude"]]
    lv, mb = d.live[first:].copy(), d.member[first:].copy()
    lv[:, S], mb[:, S] = False, False
    w, hold = d.market.window(first, len(d.dates)), cfg["targets"]["relative"]["hold"]
    ew = pick.yearly(lv, w.dates.year.to_numpy())
    plans = {"equal weight": (ew, 1)} | {k: (weights(f[first:], lv, mb, p["picks"], p["rule"], 2), hold) for k, f in F.items()}
    rows, half = [], 8 * cfg["window"]["step"]
    for cost in p["costs_per_side"]:
        bench, part = pf.simulate(w, ew, 1, cost)["equity"], []
        for k, (target, h) in plans.items():
            sim = pf.simulate(w, target, h, cost)
            ex = np.diff(np.log(sim["equity"])) - np.diff(np.log(bench))
            lo, hi = (0.0, 0.0) if k == "equal weight" else block_bootstrap_ci(ex, 20)
            part.append({"model": k, "cost": cost, **pf.summarize(sim, bench, h), "excess": ex.mean() * 252, "excess_lo": lo * 252, "excess_hi": hi * 252,
                         "excess_first8": ex[:half].mean() * 252, "excess_last9": ex[half:].mean() * 252})
        pf.add_luck_and_verdict(part)
        rows += part
    return pd.DataFrame(rows)


def own_scores(d: Data, F: dict[str, np.ndarray], first: int, cfg: dict) -> pd.DataFrame:
    """Errors against each stock's historical mean, in log returns; members apart from Samsung, which was never trained on."""
    s, rows, step = d.store, [], cfg["window"]["step"]
    who = {"members": members(d, cfg), "samsung": s.stock == s.target}
    for j, h in enumerate(cfg["targets"]["own"]["horizons"]):
        y, level, unit = d.store.y[:, j], np.zeros(len(s.day)), d.sd * np.sqrt(h)
        for v in range(first, len(d.dates), step):
            past = np.isfinite(y) & (s.day + h < v)
            k, tot = np.bincount(s.stock[past], minlength=len(s.symbols)), np.bincount(s.stock[past], y[past], len(s.symbols))
            m = np.where(k >= 250, tot / np.maximum(k, 1), 0.0)
            now = (s.day >= v) & (s.day < v + step)
            level[now] = m[s.stock[now]]
        for g, use in who.items():
            for m, f in F.items():
                mu = f[:, j] * unit
                at = np.flatnonzero(use & np.isfinite(y) & np.isfinite(mu) & (s.day >= first))
                w = day_weight(s.day[at], len(d.dates))
                e, b = ((y - mu)[at] / unit[at]) ** 2, ((y - level)[at] / unit[at]) ** 2
                up, down = mu[at] > 0, mu[at] < 0
                rows.append({"group": g, "h": h, "model": m, "r2": 1 - (w * e).sum() / (w * b).sum(),
                             "mae_ratio": (w * np.abs((y - mu)[at])).sum() / (w * np.abs((y - level)[at])).sum(),
                             "up_precision": (y[at] > 0)[up].mean() if up.any() else np.nan, "down_precision": (y[at] < 0)[down].mean() if down.any() else np.nan,
                             "up_share": (y[at] > 0).mean(), "down_share": (y[at] < 0).mean(), "up_calls": int(up.sum()), "down_calls": int(down.sum())})
    return pd.DataFrame(rows)


def stamp(cfg: dict) -> dict:
    files = ("src/tchin/gl/data.py", "src/tchin/gl/run.py", "src/tchin/train/fit_panel.py", "src/tchin/train/fit.py", "src/tchin/train/losses.py")
    return {"written_at": mf.utc_now(), "config": cfg, "config_sha256": mf.sha256_lf(CONFIG), "code_sha256": {f: mf.sha256_lf(Path(f)) for f in files},
            "scope": "development windows only; the locked period P is not used", "environment": mf.environment(), **mf.git_info()}


def forecasts(d: Data, tab: Table, y: np.ndarray, purges, key: str, cfg: dict, names, device) -> tuple[dict, dict]:
    n_w = len(range(cfg["window"]["first_test"], len(d.dates), cfg["window"]["step"]))
    F, logs, art = {m: np.full(y.shape, np.nan) for m in names}, {}, OUT / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    for k in range(n_w):
        npz, js = art / f"{key}_{k:02d}.npz", art / f"{key}_{k:02d}.json"
        if not js.exists():
            f, log = window(d, tab, y, purges, k, cfg, names, device)
            rows = np.flatnonzero(np.isfinite(f[names[0]][:, 0]))
            np.savez_compressed(npz, rows=rows, **{m: v[rows] for m, v in f.items()})
            js.write_text(json.dumps(log, default=float), encoding="utf-8")
        logs[k], z = json.loads(js.read_text(encoding="utf-8")), np.load(npz)
        for m in names:
            F[m][z["rows"]] = z[m]
        print(key, k, {m: round(logs[k][f"{m}_seconds"], 1) for m in names}, flush=True)
    return F, logs


def real(d: Data, tab: Table, cfg: dict, info: dict, device) -> dict:
    first, half, t = cfg["window"]["first_test"], 8 * cfg["window"]["step"], cfg["targets"]
    rel = relative_target(d, t["relative"]["clip"], cfg["exclude"])
    R, log_r = forecasts(d, tab, d.rows(rel)[:, None], [t["relative"]["purge"]], "relative", cfg, MODELS, device)
    grid = {m: d.grid(np.arange(len(f)), f[:, 0]) for m, f in R.items()}
    seen = np.where(np.isfinite(rel), d.ret, np.nan)[first:]
    ic = {m: daily_ic(g[first:], seen) for m, g in grid.items()}
    verdict = judge(ic, half)
    s = d.store
    big = d.grid(np.arange(len(s.day)), np.where(s.rank_train <= 50, 1.0, np.nan))[first:]
    table = []
    for m, x in ic.items():
        x50 = daily_ic(grid[m][first:], np.where(np.isfinite(big), seen, np.nan))
        table += [{"model": m, "part": p, "rank_ic": np.nanmean(v), "t": hac_mean_test(v, h=21)["t_stat"], "days": int(np.isfinite(v).sum())}
                  for p, v in {"all": x, "first8": x[:half], "last9": x[half:], "50 largest": x50}.items()]
    cash = money(d, grid, first, cfg)
    c = cash[(cash["model"] == "chin") & (cash["cost"] == cfg["money"]["judged_cost"])].iloc[0]
    verdict["money"] = {"over_all_members": bool(c["excess_lo"] > 0), "profit": bool(c["final_krw"] > pf.START_CAPITAL)}
    hs = t["own"]["horizons"]
    own_f, log_o = forecasts(d, tab, own_target(s.y, d.sd, hs, t["own"]["clip"]), hs, "own", cfg, MODELS, device)
    own = own_scores(d, own_f, first, cfg)
    pd.DataFrame(ic, index=d.dates[first:]).to_csv(OUT / "daily_rank_ic.csv", index_label="date")
    table = pd.DataFrame(table)
    for name, q in {"rank_ic": table, "portfolios": cash, "own_target": own}.items():
        q.to_csv(OUT / f"{name}.csv", index=False)
    mf.write_json(OUT / "manifest.json", {"verdict": verdict, "logs": {"relative": log_r, "own": log_o}, "panel": info, "first": str(d.dates[first].date()),
                                          "last": str(d.dates[-1].date()), **stamp(cfg)})
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 300)
    print(table.round(4).to_string(index=False), "\n", cash[["model", "cost", "final_krw", "max_drawdown", "turnover_per_year", "excess", "excess_lo", "excess_hi",
                                                             "excess_first8", "excess_last9"]].round(4).to_string(index=False))
    print(own.round(4).to_string(index=False), "\n", json.dumps(verdict, indent=1))
    return verdict


def main(argv: list[str] | None = None) -> int:
    from src.tchin.models.baselines.deep import resolve_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    cfg, device = rr.load_config(CONFIG), resolve_device()
    if not (a.time or a.synthetic):
        saved = json.loads((OUT / "synthetic.json").read_text(encoding="utf-8")) if (OUT / "synthetic.json").exists() else None
        if saved is None or not saved["verdict"]["passes"] or saved["config_sha256"] != mf.sha256_lf(CONFIG):
            print("the synthetic gates do not hold for this configuration; the real run is not allowed")
            return 1
    t0 = time.perf_counter()
    d, info = load(cfg)
    assert d.dates[-1] < pd.Timestamp("2024-12-19")  # REQ: SPEC-§8.1-04
    tab = Table(d, cfg)
    use = members(d, cfg)
    print("loaded", round(time.perf_counter() - t0), "s; rows", len(use), "member rows", int(use.sum()), "stocks", len(np.unique(d.store.stock[use])),
          "groups", d.layout.p, "own columns", d.store.own.shape[1], "table", tab.own.shape[1] + tab.day.shape[1], flush=True)
    if a.time:
        y, _ = planted(d, relative_target(d, cfg["targets"]["relative"]["clip"], cfg["exclude"]), "pair", 99, cfg["synthetic"])
        for key, v, p in (("relative", d.rows(y)[:, None], [21]), ("own", np.repeat(d.rows(y)[:, None], 5, 1), cfg["targets"]["own"]["horizons"])):
            _, log = window(d, tab, v, p, 16, cfg, MODELS, device)
            print(key, json.dumps(log, default=float), flush=True)
        return 0
    (synthetic(d, tab, cfg, device) if a.synthetic else real(d, tab, cfg, info, device))
    return 0


if __name__ == "__main__":
    sys.exit(main())
