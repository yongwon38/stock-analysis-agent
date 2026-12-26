"""Size of the coming moves of 50 stocks: layers on top of GARCH-t against GARCH-t, GJR-t and EGARCH-t. Development days only.

    python -m src.tchin.rb.panel_volatility

log f = log GARCH-t + intercept + sum of terms, fitted by the QLIKE loss. Every term keeps its own share of log f.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from scipy.stats import t as student

from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.rb import stages as S
from src.tchin.rb.bank import shift
from src.tchin.stdf import panel as P
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/panel_volatility.yaml"), Path("experiments/panel_volatility")
JOBS, FLOOR = 12, 1e-6
KINDS = {"GARCH-t": {"vol": "GARCH", "p": 1, "q": 1}, "GJR-t": {"vol": "GARCH", "p": 1, "o": 1, "q": 1}, "EGARCH-t": {"vol": "EGARCH", "p": 1, "o": 1, "q": 1}}


# ------------------------------------------------------------------ data


def ahead(r: np.ndarray, h: int, f=np.mean) -> np.ndarray:
    """f of the next h daily values; r[t] is the return from day t to t + 1. NaN if one of them is missing."""
    out = np.full(r.shape, np.nan)
    w = np.lib.stride_tricks.sliding_window_view(r, h, axis=-1)
    out[..., : w.shape[-2]] = f(w, axis=-1)
    return out


def high_low(px: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """Parkinson variance of each day; missing where the day was not traded or its prices contradict each other."""
    q = px.set_index("trade_date").reindex(dates)
    top, low = q[["open", "close"]].max(axis=1), q[["open", "close"]].min(axis=1)
    ok = (q["volume"] > 0) & (q["low"] > 0) & (q["high"] >= top) & (q["low"] <= low)
    return (np.log(q["high"].where(ok) / q["low"].where(ok)) ** 2 / (4 * np.log(2))).to_numpy(float)


def roll(x: np.ndarray, w: int, how: str = "mean") -> np.ndarray:
    return getattr(pd.DataFrame(x.T).rolling(w, min_periods=max(1, w // 2)), how)().to_numpy().T


# ------------------------------------------------------------------ GARCH


def draws(nu: float, seed: int):
    """Seeded standardized Student-t numbers for the simulated EGARCH paths."""
    rng = np.random.default_rng(seed)
    return lambda size: rng.standard_t(nu, size) * np.sqrt((nu - 2) / nu)


def garch(past: np.ndarray, days: np.ndarray, v: int, end: int, hs: list[int], seed: int) -> dict:
    """All three models of one stock. past: finite daily returns known on ``days``; parameters from days < v, forecasts for v <= day < end.

    Returns the mean forecast variance of the next h days: GARCH-t for every day (training days with the same parameters), the others for the block.
    """
    from arch import arch_model

    n0 = int((days < v).sum())
    x = past[days < end]
    s, H = float(np.std(x[:n0])), max(hs)
    w, out = x / s, {}
    known = pd.Series(x[:n0] ** 2).rolling(22).mean().dropna()
    out["limits"] = (max(float(known.min()), FLOOR), float(known.max()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, kw in KINDS.items():
            f = lambda a, kw=kw: arch_model(a, mean="Constant", dist="t", rescale=False, **kw)  # noqa: E731
            par = f(w[:n0]).fit(disp="off").params
            how = {"start": 0} if name == "GARCH-t" else {"start": n0}
            if name == "EGARCH-t":
                how |= {"method": "simulation", "simulations": 1000, "rng": draws(float(par["nu"]), seed)}
            got = f(w).fix(par).forecast(horizon=H, reindex=False, **how).variance.to_numpy() if len(w) > how["start"] else np.zeros((0, H))
            out[name] = {h: got[:, :h].mean(1) * s * s for h in hs}
            if name == "GARCH-t":
                out["nu"], out["mean"] = max(float(par["nu"]), 2.05), float(par["mu"]) * s
    out["days"], out["n0"] = days[days < end], n0
    return out


# ------------------------------------------------------------------ the layers


def qlike(y: np.ndarray, logf: np.ndarray) -> np.ndarray:
    y = np.maximum(y, FLOOR)
    return y * np.exp(-logf) - np.log(y) + logf - 1


def fit(z: np.ndarray, base: np.ndarray, y: np.ndarray, pen: float, stock: np.ndarray | None = None, k: int = 0, dev: float = 0.0, steps: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """min mean QLIKE(y, base + z b + z[:, :k] d_stock) + pen/2 |b|^2 + dev/2 mean |d_stock|^2, intercept free. Convex: Newton with step halving.

    z has the intercept first. Returns b [q] and d [stocks, k].
    """
    n, q = z.shape
    A = int(stock.max()) + 1 if stock is not None else 0
    at = [np.flatnonzero(stock == a) for a in range(A)]
    P1, b, d = np.r_[0.0, np.full(q - 1, pen)], np.zeros(q), np.zeros((A, k))
    y = np.maximum(y, FLOOR)

    def value(b, d):
        eta = base + z @ b
        if A:
            eta = eta + (z[:, :k] * d[stock]).sum(1)
        return eta, float(np.mean(y * np.exp(-eta) + eta) + 0.5 * P1 @ b ** 2 + (0.5 * dev / A * (d ** 2).sum() if A else 0.0))

    eta, now = value(b, d)
    for _ in range(steps):
        w = y * np.exp(-eta)
        g, Hs = z.T @ (1 - w) / n + P1 * b, z.T @ (w[:, None] * z) / n + np.diag(P1 + 1e-10)
        inner = []
        rhs, M = g.copy(), Hs.copy()
        for a in range(A):
            i, za = at[a], z[at[a]]
            u = za[:, :k]
            ga, C = u.T @ (1 - w[i]) / n + dev / A * d[a], za.T @ (w[i, None] * u) / n
            Hi = np.linalg.inv(u.T @ (w[i, None] * u) / n + dev / A * np.eye(k))
            inner.append((ga, C, Hi))
            rhs, M = rhs - C @ Hi @ ga, M - C @ Hi @ C.T
        db = -np.linalg.solve(M, rhs)
        dd = np.stack([-Hi @ (ga + C.T @ db) for ga, C, Hi in inner]) if A else d
        size = 1.0
        while size > 1e-6:
            e2, new = value(b + size * db, d + size * dd)
            if np.isfinite(new) and new <= now:
                break
            size /= 2
        done = now - new < 1e-10
        if new <= now:
            b, d, eta, now = b + size * db, d + size * dd, e2, new
        if done:
            break
    return b, d


# ------------------------------------------------------------------ the test


def terms(d, p: P.Panel, member: np.ndarray, hl: np.ndarray, r: np.ndarray, kit) -> dict[str, np.ndarray]:
    """Everything known at the close of a day that does not depend on the GARCH fit. Each [A, n]."""
    lv = lambda x: np.log(x + FLOOR)  # noqa: E731
    out = {f"hl{w}": lv(roll(hl, w)) for w in (1, 5, 22)}
    out |= {"r1": np.minimum(r, 0), "r5": np.minimum(roll(r, 5, "sum"), 0)}
    m = P.day_mean(hl, member)[None]
    wide = lambda x: np.broadcast_to(x, r.shape)  # noqa: E731
    out |= {f"market{w}": wide(lv(roll(m, w))) for w in (1, 5, 22)}
    sox = kit.raw["sox"][None] ** 2
    return out | {f"sox{w}": wide(lv(roll(sox, w))) for w in (5, 22)} | {"vix": wide(np.log(kit.raw["vix_level"])[None])}


def design(x: dict, g: np.ndarray, i: np.ndarray, t: np.ndarray, c: dict) -> dict[str, np.ndarray]:
    """Columns of V1 and V2 for the pairs (stock i, day t); g: log GARCH-t variance of the same pairs."""
    z = {f"range{w}": x[f"hl{w}"][i, t] - g for w in (1, 5, 22)}
    z |= {"fall1": x["r1"][i, t] / np.exp(g / 2), "fall5": x["r5"][i, t] / np.exp(g / 2) / np.sqrt(5)}
    return z | {k: x[k][i, t] for k in c["layers"]["V2"]}


def standard(z: np.ndarray, rows: np.ndarray, clip: list[float]) -> np.ndarray:
    return S.scale_fill(np.clip(z, *np.nanquantile(z[rows], clip, axis=0)), rows)


def run(c: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    t0, d = time.perf_counter(), S.load()
    say = lambda *a: print(f"{time.perf_counter() - t0:7.0f}s", *a, flush=True)  # noqa: E731
    kit, hs, step = S.Kit(d), c["horizons"], d.cfg["grid"]["step"]
    p = P.load(d, c["panel"]["size"])
    member, y1 = p.rank <= c["panel"]["size"], p.y["CC"]
    r = np.stack([shift(q, 1) for q in y1])        # the return that ended on day t
    hl = np.stack([high_low(pd.read_parquet(Path(d.cfg["panel"]["raw"]) / f"{s}.parquet"), d.dates) for s in p.symbols])
    x = terms(d, p, member, hl, r, kit)
    y = {h: ahead(y1 ** 2, h) for h in hs}
    total = {h: ahead(y1, h, np.sum) for h in hs}
    names = [*c["layers"]["V1"], *c["layers"]["V2"]]
    pairs = [q.split("*") for q in c["layers"]["V3"]]
    k1, k2 = len(c["layers"]["V1"]), len(names)
    width = {"V0": 1, "V1": 1 + k1, "V2": 1 + k2, "V3": 1 + k2 + len(pairs)}
    rows_out, log = [], []
    starts = [d.first_test + step * w for w in range(c["windows"])]
    for v in starts:
        end = min(v + step, d.n)
        seen = np.isfinite(r)
        use = [i for i in range(len(r)) if seen[i, :v].sum() >= c["panel"]["min_days"] and member[i, v:end].any()]
        got = Parallel(n_jobs=JOBS)(delayed(garch)(r[i][seen[i]], np.flatnonzero(seen[i]), v, end, hs, c["seed"] + 1000 * v + i) for i in use)
        lim = np.log(np.array([q["limits"] for q in got])) + np.log(c["limits"])
        for h in hs:
            i = np.concatenate([np.full(len(q["days"]), a) for a, q in enumerate(got)])        # position in ``use``
            t = np.concatenate([q["days"] for q in got])
            who = np.array(use)[i]
            g = np.clip(np.log(np.concatenate([q["GARCH-t"][h] for q in got])), lim[i, 0], lim[i, 1])
            yy = y[h][who, t]
            old = np.concatenate([np.arange(len(q["days"])) >= 250 for q in got])              # the first year of a stock only starts its GARCH
            tr = np.flatnonzero(np.isfinite(yy) & old & member[who, t] & (t + h < v))
            te = np.flatnonzero(np.isfinite(yy) & (t >= v) & member[who, t])
            fit_in, inner = tr[t[tr] + h < v - c["fit"]["inner_days"]], tr[t[tr] >= v - c["fit"]["inner_days"]]
            q = design(x, g, who, t, c)
            raw = np.column_stack([q[k] for k in names])

            def full(rows, raw=raw, c=c):
                z = standard(raw, rows, c["fit"]["clip"])
                prod = np.column_stack([z[:, names.index(a)] * z[:, names.index(b)] for a, b in pairs])
                return np.column_stack([np.ones(len(z)), z, standard(prod, rows, c["fit"]["clip"])])

            zi, z = full(fit_in), full(tr)
            pred, note = {"GARCH-t": g[te]}, {"window": v, "h": h, "stocks": len(use), "train": len(tr), "test": len(te)}
            for name in ("GJR-t", "EGARCH-t"):
                f = np.full(len(i), np.nan)
                f[t >= v] = np.concatenate([a[name][h] for a in got])
                note[f"{name} not finite"] = int((~np.isfinite(f[te])).sum())
                pred[name] = np.clip(np.where(np.isfinite(f[te]), np.log(np.maximum(f[te], 1e-12)), g[te]), lim[i[te], 0], lim[i[te], 1])
            for name, w in width.items():
                score = lambda b: float(qlike(yy[inner], g[inner] + zi[inner, :w] @ b).mean())  # noqa: E731, B023
                pens = c["fit"]["penalties"] if w > 1 else [0.0]
                pen = min(pens, key=lambda a: score(fit(zi[fit_in, :w], g[fit_in], yy[fit_in], a)[0]))  # noqa: B023
                b, _ = fit(z[tr, :w], g[tr], yy[tr], pen)
                pred[name] = np.clip(g[te] + z[te, :w] @ b, lim[i[te], 0], lim[i[te], 1])
                note |= {f"{name} penalty": pen, **({f"{name} {k}": float(a) for k, a in zip(["intercept", *names, *c["layers"]["V3"]], b, strict=False)} if name in ("V1", "V3") else {})}
            w, k = width["V3"], 1 + k1

            def with_stocks(z, rows, at, dev, pen, w=w, k=k):
                b, e = fit(z[rows, :w], g[rows], yy[rows], pen, i[rows], k, dev)  # noqa: B023
                e = np.vstack([e, np.zeros((len(use) - len(e), k))])             # noqa: B023 - a stock without a training row takes the shared values
                return g[at] + z[at, :w] @ b + (z[at, :k] * e[i[at]]).sum(1)     # noqa: B023

            dev = min(c["fit"]["deviation_penalties"], key=lambda a: float(qlike(yy[inner], with_stocks(zi, fit_in, inner, a, pen)).mean()))  # noqa: B023
            pred["V4"], note["V4 penalty"] = np.clip(with_stocks(z, tr, te, dev, pen), lim[i[te], 0], lim[i[te], 1]), dev
            log.append(note)
            nu, mean = (np.array([a[k] for a in got])[i[te]] for k in ("nu", "mean"))
            rows_out.append(pd.DataFrame({"window": v, "h": h, "symbol": np.array(p.symbols)[who[te]], "day": t[te], "y": yy[te], "total": total[h][who[te], t[te]], "nu": nu, "mean": mean * h, **pred}))
        say("window", v, "stocks", len(use))
    out = pd.concat(rows_out, ignore_index=True)
    return out, pd.DataFrame(log), {"snapshot_sha256": d.sha256, "seconds": time.perf_counter() - t0, "first_day": str(d.dates[out.day.min()].date()), "last_day": str(d.dates[out.day.max()].date()), "symbols": int(out.symbol.nunique())}


MODELS = ["GARCH-t", "GJR-t", "EGARCH-t", "V0", "V1", "V2", "V3", "V4"]


def daily(t: pd.DataFrame) -> pd.DataFrame:
    """Mean loss of the stocks of a day, per model."""
    return pd.DataFrame({m: qlike(t["y"].to_numpy(), t[m].to_numpy()) for m in MODELS}).groupby(t["day"].to_numpy()).mean()


def versus(a: pd.DataFrame, new: str, old: str, block: int) -> dict:
    x, base = (a[old] - a[new]).to_numpy(), float(a[old].mean())
    lo, hi = block_bootstrap_ci(x, block)
    return {"reduction": float(x.mean()) / base, "lo": lo / base, "hi": hi / base}


def judge(t: pd.DataFrame, c: dict) -> dict:
    """The fixed gates on the decision horizon."""
    t = t[t["h"] == c["decision_horizon"]].reset_index(drop=True)
    a, refs, block, out = daily(t), c["references"], c["bootstrap"]["block_days"], {}
    out["V1"] = {r: versus(a, "V1", r, block) for r in refs}
    reached = "V1" if all(q["reduction"] >= c["gates"]["first"]["loss_reduction_at_least"] and q["lo"] > 0 for q in out["V1"].values()) else None
    go = reached is not None
    for old, new in (("V1", "V2"), ("V2", "V3"), ("V3", "V4")):
        out[new] = {old: versus(a, new, old, block), "tested": go}
        go = go and out[new][old]["lo"] > 0
        reached = new if go else reached
    out["reached"] = reached
    if reached:
        half = len(a) // 2
        own = daily(t[t["symbol"] == "005930"].reset_index(drop=True))
        out["halves"] = [{r: versus(q, reached, r, block)["reduction"] for r in refs} for q in (a.iloc[:half], a.iloc[half:])]
        out["samsung"] = {r: versus(own, reached, r, block) for r in refs}
        ok = all(q > 0 for w in out["halves"] for q in w.values()) and all(q["reduction"] >= 0 for q in out["samsung"].values())
    out["adopted"] = reached if reached and ok else None
    return out


def summary(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h, q in t.groupby("h"):
        for who, s in {"all": q, "samsung": q[q["symbol"] == "005930"]}.items():
            s = s.reset_index(drop=True)
            a, size = daily(s), np.log(np.sqrt(s["y"]) + 1e-3)
            for m in MODELS:
                sd = np.sqrt(np.exp(s[m]) * h * (s["nu"] - 2) / s["nu"]) * student.ppf(0.9, s["nu"])
                rows.append({"h": h, "who": who, "model": m, "qlike": a[m].mean(), "less_than_garch": 1 - a[m].mean() / a["GARCH-t"].mean(), "corr2_log_size": np.corrcoef(size, s[m])[0, 1] ** 2,
                             "inside80": float(((s["total"] - s["mean"]).abs() <= sd).mean()), "half_width80": float(sd.mean()), "rows": len(s), "days": len(a)})
    return pd.DataFrame(rows)


def main() -> int:
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
    t, log, info = run(c)
    t.to_parquet(OUT / "artifacts" / "forecasts.parquet")
    log.to_csv(OUT / "fits.csv", index=False)
    table, got = summary(t), judge(t, c)
    table.to_csv(OUT / "summary.csv", index=False)
    five = daily(t[t["h"] == c["decision_horizon"]].reset_index(drop=True))
    more = {b: {m: versus(five, m, "GARCH-t", b) for m in ("V1", "V2", "V3", "V4")} for b in c["bootstrap"]["also"]}
    mf.write_json(OUT / "manifest.json", {"written_at": mf.utc_now(), "config": c, "config_sha256": mf.sha256_lf(CONFIG), "decision": got, "other_block_lengths": more, **info,
                                          "scope": "development days only; the locked period P is not used", "environment": mf.environment(), **mf.git_info()})
    print(json.dumps(got, indent=1))
    print(table.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
