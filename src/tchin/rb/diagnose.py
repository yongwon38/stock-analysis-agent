"""Why RB-HR-CHIN does not beat R0: light diagnostics for docs/research/s0/rb_hr_chin_diagnosis_report.md.

Development windows only (rows from the locked period are cut in ``load``). No model is chosen here. Every number is
exploratory: the 17 windows were already read by earlier experiments.
"""
from __future__ import annotations

import copy
import json
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.hr.core import hac_var_of_mean, robust_scale, train_rows
from src.tchin.rb import stages as S
from src.tchin.rb.synthetic import noises, signals
from src.tchin.stdf import models as M

OUT = Path("experiments/rb_diagnosis")
RUN = Path("experiments/rb_hr_chin/artifacts/predictions.parquet")
PANEL = Path("experiments/hr_chin_panel/artifacts/panel_records.parquet")
CLIP = (0.005, 0.995)


def clipped(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Every column limited to its 0.5% and 99.5% training quantiles, as the inputs of R0 are."""
    return np.clip(x, *np.nanquantile(x[rows], CLIP, axis=0))


def predictions(d) -> pd.DataFrame:
    p = pd.read_parquet(RUN)
    p = p[p["target"] == "CC"]
    t = p.pivot(index="origin", columns="model", values="mu")
    one = p[p["model"] == "R0"].set_index("origin")
    return t.assign(y=one["y"], m=one["m"]).dropna(subset=["y", "m", "R0"])


def sign_test(e: np.ndarray, x: np.ndarray, rng: np.random.Generator, n: int = 2000) -> dict:
    """In-sample R2 of e on x against the same regression with random signs on e.

    The size of every day's error stays in place, so large errors on days with large inputs do not count as information.
    """
    z = x - x.mean(0)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    u = u[:, s > s[0] * 1e-8]
    e = e - e.mean()
    real = float(((u.T @ e) ** 2).sum() / (e @ e))
    null = ((u.T @ (e[:, None] * rng.choice([-1.0, 1.0], (len(e), n)))) ** 2).sum(0) / (e @ e)
    return {"columns": u.shape[1], "r2_in_sample": real, "r2_by_chance": null.mean(), "excess": real - null.mean(), "p": (1 + (null >= real).sum()) / (1 + n)}


def stability(e: np.ndarray, x: np.ndarray, alphas=(0.03, 0.3, 3.0, 30.0)) -> dict:
    """R2 on each fifth of the days from a ridge fitted on the other four (it reads the future, so it is no forecast), best alpha.

    ``agreement``: correlation between the coefficients of the first and of the second half.
    """
    fold, best = np.arange(len(e)) * 5 // len(e), -np.inf
    for a in alphas:
        f = np.empty(len(e))
        for k in range(5):
            i, o = fold != k, fold == k
            f[o] = x[o] @ np.linalg.solve(x[i].T @ x[i] / i.sum() + a * np.eye(x.shape[1]), x[i].T @ e[i] / i.sum())
        best = max(best, 1 - float(((e - f) ** 2).sum() / (e @ e)))
    h = len(e) // 2
    b = [np.linalg.solve(x[q].T @ x[q] / h + 0.3 * np.eye(x.shape[1]), x[q].T @ e[q] / h) for q in (slice(0, h), slice(h, 2 * h))]
    return {"r2_other_periods": best, "agreement": float(np.corrcoef(*b)[0, 1])}


def information(d, kit, t: pd.DataFrame, rng) -> pd.DataFrame:
    """Is there any linear signal left for the new inputs after R0?"""
    at = d.dates.isin(t.index)
    rows = np.flatnonzero(at)
    e, late = (t["y"] - t["R0"]).to_numpy(), t.index >= "2011-10-01"
    sets = {"R0 inputs on y": d.x["close"]} | {f"family {f}": kit.bank.x[f] for f in S.FAMILIES}
    sets |= {"all families": np.column_stack([kit.bank.x[f] for f in S.FAMILIES]), "60 products": kit.product("lag", d.starts[-1])}
    out = []
    for name, x in sets.items():
        v = (t["y"] - t["m"]).to_numpy() if name.startswith("R0") else e
        z = S.scale_fill(clipped(x, rows), rows)[rows]
        for part, keep in {"all": np.ones(len(e), bool), "from 2011-10": late}.items():
            out.append({"inputs": name, "period": part, "days": int(keep.sum()), **sign_test(v[keep], z[keep], rng), **stability(v[keep], z[keep])})
    return pd.DataFrame(out)


def overlap(d, kit) -> pd.DataFrame:
    """Share of the variance of each new feature that is a linear function of the inputs of R0."""
    rows = np.arange(d.first_test, d.n)
    z = S.scale_fill(clipped(d.x["close"], rows), rows)[rows]
    q = np.linalg.qr(z[:, z.std(0) > 0])[0]
    out = []
    for f in S.FAMILIES:
        x = S.scale_fill(clipped(kit.bank.x[f], rows), rows)[rows]
        for n, c in zip(kit.bank.names[f], x.T, strict=True):
            out.append({"family": f, "feature": n, "r2_from_r0_inputs": float(((q.T @ c) ** 2).sum() / (c @ c))})
    return pd.DataFrame(out)


def cost(d, kit, y: np.ndarray, base: np.ndarray) -> pd.DataFrame:
    """Expected gain of ridge on the 60 products under a stable world with independent noise, in R2 points.

    noise: E[(z (b_hat - E b_hat))^2] / sigma^2. gain(rho): signal kept minus noise when the true coefficients are equal in size
    and explain rho. spread: mean square of the standardized products inside the test block (1 on the training rows).
    """
    ok, out = np.isfinite(y - base), []
    for v in d.starts:
        if v < d.first_test:
            continue
        rows, test = train_rows(ok, v, 1), np.arange(v, min(v + 250, d.n))
        x = kit.product("lag", v)
        for name, z in {"as built": S.scale_fill(x, rows), "clipped": S.scale_fill(clipped(x, rows), rows)}.items():
            g, go = z[rows].T @ z[rows] / len(rows), z[test].T @ z[test] / len(test)
            for a in (0.03, 0.3, 3.0, 30.0):
                b = np.linalg.inv(g + a * np.eye(len(g)))
                noise, one = float(np.trace(go @ b @ g @ b)) / len(rows), np.trace(go) / len(g)
                r = {"block": v, "start": d.dates[v].date(), "design": name, "alpha": a, "n": len(rows), "spread": one, "share_top_1pct_days": float(np.sort((z[rows] ** 2).sum(1))[-len(rows) // 100:].sum() / (z[rows] ** 2).sum()), "largest": float(np.abs(z[test]).max()), "noise": noise}
                bias = a * a * float(np.trace(go @ b @ b)) / len(g)
                for rho in (0.005, 0.01, 0.03):
                    r[f"gain_{rho}"] = rho * (one - bias) - noise
                out.append(r)
    return pd.DataFrame(out)


def where(d, t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Added R2 against R0 by window, on extreme days, and the smallest true gain these days can confirm."""
    base, blk = (t["y"] - t["m"]) ** 2, (np.arange(len(t)) // 250)
    models = ["E1", "E2", "E3", "E4", "E5", "E5-all", "E5-P", "E7-1", "E7-1-hier", "E7-2", "E6-M"]
    models = [m for m in models if m in t]
    gain = pd.DataFrame({m: ((t["y"] - t["R0"]) ** 2 - (t["y"] - t[m]) ** 2) / base.sum() for m in models})
    win = gain.groupby(blk).sum()
    win.insert(0, "start", [t.index[i * 250].date() for i in win.index])
    move = (t["y"].abs()).rank(ascending=False)
    ext, power = [], []
    for m in models:
        g = gain[m]
        ext.append({"model": m, "total": g.sum(), "largest 1% of moves": g[move <= len(t) * 0.01].sum(), "other 99%": g[move > len(t) * 0.01].sum(),
                    "ten worst days": g.nsmallest(10).sum(), "ten best days": g.nlargest(10).sum()})
        x = g.to_numpy() * len(t)
        se = float(np.sqrt(hac_var_of_mean(x[None], 1)[0]))
        power.append({"model": m, "added": x.mean(), "se": se, "gain_seen_4_of_5_times": 2.8 * se, "years_for_0.2%": (2.8 * se / 0.002) ** 2 * len(t) / 246})
    return win, pd.DataFrame(ext), pd.DataFrame(power)


def clip_check(d, kit, t: pd.DataFrame) -> pd.DataFrame:
    """One change to the 60-product ridge on R0: products limited like the inputs of R0. Synthetic recovery and real added R2."""
    y = d.y["CC"]
    live = np.isfinite(y)
    base, lvl = S.linear(kit, y, 1), M.level(d, y, 1)
    alphas = kit.c["product"]["alphas"]
    sets = [S.Setting("lag", "ridge", a, size=(60, 1, 59, -a)) for a in alphas]

    def fit(lab, b, l, clip):  # noqa: E741
        ok = np.isfinite(lab - b)
        design = (lambda v: clipped(kit.product("lag", v), train_rows(ok, v, 1))) if clip else (lambda v: kit.product("lag", v))
        f = S.residual_walk(d, lab[None], 1, b[None], design, alphas, sets, alphas.index(3.0))
        return S.finish(d, "p", lab[None], 1, b[None], l[None], f).served[0]

    def hier(lab, b, l, clip):  # noqa: E741
        k = kit
        if clip:
            ok, k = np.isfinite(lab - b), copy.copy(kit)
            k.product = lambda kind, v: clipped(kit.product(kind, v), train_rows(ok, v, 1))
        f = S.hierarchy(k, lab[None], 1, b[None])[0]
        return S.finish(d, "h", lab[None], 1, b[None], l[None], f).served[0]

    models = {"ridge": fit, "hierarchical": hier}
    sse = lambda lab, mu, ok: float(((lab - mu)[ok] ** 2).sum())  # noqa: E731
    out = []
    for model, clip in product(models, (False, True)):
        mu, ok = models[model](y, base, lvl, clip), live & (np.arange(d.n) >= d.first_test) & np.isfinite(base)
        x = ((y - base)[ok] ** 2 - (y - mu)[ok] ** 2) / np.mean((y - lvl)[ok] ** 2)
        out.append({"label": "real", "model": model, "clipped": clip, "value": x.mean(), "lo_hi": [round(float(q), 5) for q in block_bootstrap_ci(x, 20)]})
    sig, noise = signals(kit), noises(d, np.random.default_rng(d.cfg["seed"]))["normal"]
    for name, rho in product(("leadlag", "shock", "dependence", "diffuse", "regime"), (0.01, 0.03)):
        s = np.sqrt(rho) * sig[name]
        lab = np.where(live, s + np.sqrt(1 - rho) * noise, np.nan)
        b, l = S.linear(kit, lab, 1), M.level(d, lab, 1)  # noqa: E741
        ok = live & (np.arange(d.n) >= d.first_test) & np.isfinite(b)
        r2 = lambda mu: 1 - sse(lab, mu, ok) / sse(lab, l, ok)  # noqa: E731, B023
        for model, clip in product(models, (False, True)):
            out.append({"label": name, "rho": rho, "model": model, "clipped": clip, "value": r2(models[model](lab, b, l, clip)) / r2(l + s)})
    return pd.DataFrame(out)


def repaired(d, kit) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores and money of the product stages on R0 with the products limited, beside the same stages as built."""
    from src.tchin.rb import evaluate as R

    y, b, k = d.y["CC"], R.Book(d), copy.copy(kit)
    base = b.mu["CC", "R0"] = S.linear(kit, y, 1)
    ok = np.isfinite(y - base)
    k.product = lambda kind, v: clipped(kit.product(kind, v), train_rows(ok, v, 1))
    for tag, q in {"as built": kit, "clipped": k}.items():
        b.stage("CC", f"ridge {tag}", "R0", S.product_ridge(q, y[None], 1, base[None]))
        b.stage("CC", f"hierarchical {tag}", "R0", S.hierarchy(q, y[None], 1, base[None])[0])
    names = [m for t, m in b.mu if t == "CC"]
    score = pd.DataFrame([{"model": m, **R.R.score(d, y, b.mu["CC", m], b.lvl["CC"], base, 1)} for m in names])
    return score, R.R.money(b, [("CC", m) for m in names])[0]


def detectable(d, kit, t: pd.DataFrame, rng, n: int = 300) -> pd.DataFrame:
    """How often the sign test finds (p < 0.05) a planted signal of the stated share, spread at random over the columns."""
    rows, e, out = np.flatnonzero(d.dates.isin(t.index)), (t["y"] - t["R0"]).to_numpy(), []
    for name, x in {"all families": np.column_stack([kit.bank.x[f] for f in S.FAMILIES]), "60 products": kit.product("lag", d.starts[-1])}.items():
        z = S.scale_fill(clipped(x, rows), rows)[rows]
        z = z - z.mean(0)
        u, s, _ = np.linalg.svd(z, full_matrices=False)
        u = u[:, s > s[0] * 1e-8]
        for rho in (0.0, 0.0025, 0.005, 0.01, 0.02):
            hit = 0
            for _ in range(n):
                f = z @ rng.standard_normal(z.shape[1])
                v = np.sqrt(1 - rho) * e * rng.choice([-1.0, 1.0], len(e)) + np.sqrt(rho) * f / f.std() * e.std()
                null = ((u.T @ (v[:, None] * rng.choice([-1.0, 1.0], (len(e), 200)))) ** 2).sum(0)
                hit += ((u.T @ v) ** 2).sum() > np.quantile(null, 0.95)
            out.append({"inputs": name, "planted": rho, "found": hit / n})
    return pd.DataFrame(out)


def cross_section() -> pd.DataFrame:
    """Daily rank correlation of the stored 50-stock forecasts with the realized returns, by period."""
    cols = ["asset_id", "model_id", "origin_ts", "horizon", "target", "mu"]
    q = pd.read_parquet(PANEL, columns=cols, filters=[("size", "==", 50), ("member", "==", True), ("horizon", "in", [1, 5, 20]), ("model_id", "in", ["P0-S", "P0-A", "P0-B", "P1"])])
    q, out = q.dropna(subset=["target", "mu"]), []
    for (m, h), g in q.astype({"model_id": str}).groupby(["model_id", "horizon"]):
        k = g[["target", "mu"]].groupby(g["origin_ts"]).rank()
        k["day"] = g["origin_ts"]
        ic = k.groupby("day")[["target", "mu"]].apply(lambda z: np.corrcoef(z["target"], z["mu"])[0, 1] if len(z) >= 30 and z["mu"].std() > 0 else np.nan).dropna()
        for part, x in {"all": ic, "to 2011-10": ic[ic.index < "2011-10-01"], "from 2011-10": ic[ic.index >= "2011-10-01"], "from 2016-11": ic[ic.index >= "2016-11-01"]}.items():
            se = float(np.sqrt(hac_var_of_mean(x.to_numpy()[None], int(h))[0]))
            out.append({"model": m, "days_ahead": h, "period": part, "days": len(x), "rank_corr": x.mean(), "se": se, "t": x.mean() / se, "last_day": x.index.max()})
    return pd.DataFrame(out)


def volatility(d, kit) -> pd.DataFrame:
    """Do more inputs and products pay when the target is the size of the move? log of the root mean square return of the next h days."""
    r = d.y["CC"]
    s = kit.raw
    lv = lambda x, w: np.log(np.sqrt(S.rolling(x, w, "mean", max(1, w // 2))) + 1e-3)  # noqa: E731
    keys = ("samsung", "kospi", "hynix", "sox", "nvda", "usd_krw")
    f = {k: np.column_stack([lv(s[k] ** 2, w) for w in (1, 5, 22, 60)]) for k in keys}
    own, cross = f["samsung"], np.column_stack([*(f[k] for k in keys[1:]), np.log(s["vix_level"])])
    signed = np.column_stack([S.rolling(s["samsung"], w, "sum", 1) for w in (1, 5)])
    _, _, paths = M.garch_variance(d, r, 1)
    out = []
    for h in (1, 5, 20):
        fwd = np.full(d.n, np.nan)
        c = np.lib.stride_tricks.sliding_window_view(np.where(np.isfinite(r), r, np.nan) ** 2, h)
        fwd[: len(c)] = np.log(np.sqrt(c.mean(1)) + 1e-3)
        ok = np.isfinite(fwd) & (np.arange(d.n) >= S_FIRST)
        mu = {k: np.full(d.n, np.nan) for k in ("mean", "GARCH-t", "own", "own + others", "own + others + products", "trees on own + others",
                                                   "GARCH-t + others", "GARCH-t + others + products")}
        for v in d.starts:
            if v < d.first_test:
                continue
            rows, t = train_rows(ok, v, h), np.arange(v, min(v + 250, d.n))
            m = fwd[rows].mean()
            mu["mean"][t] = m
            g = 0.5 * np.log(paths[v])
            b = np.polyfit(g[rows], fwd[rows], 1)
            mu["GARCH-t"][t] = np.polyval(b, g[t])
            z1, z2 = S.scale_fill(clipped(own, rows), rows), S.scale_fill(clipped(cross, rows), rows)
            both = np.column_stack([z1, z2])
            short = both[:, [1, 2, 5, 9, 13, 17, 21, 24]]
            i, j = np.triu_indices(short.shape[1])
            prod = S.scale_fill(clipped(short[:, i] * short[:, j], rows), rows)
            for name, z, pen in (("own", z1, np.full(4, 0.01)), ("own + others", both, np.full(both.shape[1], 0.01)),
                                 ("own + others + products", np.column_stack([both, prod]), np.r_[np.full(both.shape[1], 0.01), np.full(prod.shape[1], 0.1)])):
                q = np.linalg.solve(z[rows].T @ z[rows] / len(rows) + np.diag(pen), z[rows].T @ (fwd[rows] - m) / len(rows))
                mu[name][t] = m + z[t] @ q
            # the CHIN order: the strong simple forecast first, then other markets, then products
            gz = S.scale_fill(np.column_stack([g, clipped(signed, rows)]), rows)
            wide = np.column_stack([gz, z2])
            core = np.column_stack([gz, z2[:, [1, 5, 9, 13, 17, 20]]])
            i, j = np.triu_indices(core.shape[1])
            pr2 = S.scale_fill(clipped(core[:, i] * core[:, j], rows), rows)
            for name, z, pen in (("GARCH-t + others", wide, np.r_[0.0, np.full(wide.shape[1] - 1, 0.1)]),
                                 ("GARCH-t + others + products", np.column_stack([wide, pr2]), np.r_[0.0, np.full(wide.shape[1] - 1, 0.1), np.full(pr2.shape[1], 1.0)])):
                q = np.linalg.solve(z[rows].T @ z[rows] / len(rows) + np.diag(pen), z[rows].T @ (fwd[rows] - m) / len(rows))
                mu[name][t] = m + z[t] @ q
            tree = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=100, random_state=d.cfg["seed"])
            mu["trees on own + others"][t] = tree.fit(both[rows], fwd[rows]).predict(both[t])
        at = ok & np.isfinite(mu["mean"])
        den = np.mean((fwd - mu["mean"])[at] ** 2)
        late = d.dates[at] >= "2011-10-01"
        for k in list(mu)[1:]:
            loss = lambda q: (fwd - mu[q])[at] ** 2  # noqa: E731, B023
            row = {"days_ahead": h, "model": k, "r2": 1 - loss(k).mean() / den, "r2_from_2011_10": 1 - loss(k)[late].sum() / loss("mean")[late].sum()}
            for ref in ("GARCH-t", "own", "own + others", "GARCH-t + others"):
                if ref != k:
                    x = (loss(ref) - loss(k)) / den
                    lo, hi = block_bootstrap_ci(x, max(20, 2 * h))
                    row |= {f"vs {ref}": x.mean(), f"vs {ref} lo": lo, f"vs {ref} hi": hi}
            out.append(row)
    return pd.DataFrame(out)


S_FIRST = 119


def main() -> int:
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    d = S.load()
    kit, rng = S.Kit(d), np.random.default_rng(d.cfg["seed"])
    t = predictions(d)
    y = d.y["CC"]
    base = pd.Series(t["R0"]).reindex(d.dates).to_numpy()
    full = S.linear(kit, y, 1)
    assert np.nanmax(np.abs(full - base)) < 1e-9
    win, ext, power = where(d, t)
    got = {"information": information(d, kit, t, rng), "overlap": overlap(d, kit), "cost": cost(d, kit, y, full), "windows": win, "extremes": ext,
           "power": power, "clip": clip_check(d, kit, t), "volatility": volatility(d, kit),
           "cross_section": cross_section(), "detectable": detectable(d, kit, t, np.random.default_rng(d.cfg["seed"]))}
    got["repaired"], got["repaired_money"] = repaired(d, kit)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for k, v in got.items():
        v.to_csv(OUT / f"{k}.csv", index=False)
        print(f"\n== {k}\n{v.round(5).head(60).to_string()}")
    (OUT / "manifest.json").write_text(json.dumps({"snapshot_sha256": d.sha256, "last_day": str(d.dates[-1].date()), "seed": d.cfg["seed"],
                                                   "exploratory": True, "scale": robust_scale(y[np.isfinite(y)])}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
