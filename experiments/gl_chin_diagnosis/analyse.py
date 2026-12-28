"""Tables of the diagnosis from the saved forecasts (no training).  python -m experiments.gl_chin_diagnosis.analyse"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.gl_chin_diagnosis import diagnose as dg
from src.tchin.evaluation.bootstrap import block_bootstrap_ci

OUT, ART = dg.OUT, dg.ART
pd.set_option("display.width", 250, "display.max_columns", 40)


def ci(e: np.ndarray, h: int) -> tuple[float, float]:
    return block_bootstrap_ci(e, max(20, 2 * h), n_boot=5000)


def word(lo, hi, a, b) -> str:
    return "confirmed" if (lo > 0 or hi < 0) and a * b > 0 else "supported" if a * b > 0 else "not supported"


class Real:
    def __init__(self, u):
        q = [np.load(ART / f"real_{k:02d}.npz") for k in dg.WINDOWS]
        self.u, self.at = u, np.concatenate([a["at"] for a in q])
        self.F = {n: np.concatenate([a[n] for a in q]) for n in q[0].files if n != "at" and not n.startswith("left_out")}
        self.left = {h: np.concatenate([a[f"left_out/{h}"] if f"left_out/{h}" in a.files else np.full(len(a["at"]), np.nan) for a in q]) for h in u.hs}
        self.log = {k: json.loads((ART / f"real_{k:02d}.json").read_text(encoding="utf-8")) for k in dg.WINDOWS}
        self.day, w = u.day[self.at], u.base["window"]
        self.window = (self.day - w["first_test"]) // w["step"]
        self.member, self.me = u.member[self.at], u.samsung[self.at]
        row = u.inp.row[self.at]
        self.z = {h: u.z[self.at, j] for j, h in enumerate(u.hs)}
        self.y = {h: u.y[row, j] - u.mean[row, j] for j, h in enumerate(u.hs)}      # own return - own past mean
        self.unit = {h: u.unit[row, j] for j, h in enumerate(u.hs)}
        old = np.load("experiments/fd_full/artifacts/final.npz")                      # R0 of every stock, trained on that stock alone
        held = np.flatnonzero(u.member | u.samsung)
        assert old["at"].max() < len(held)
        r0 = np.full((len(u.day), 3), np.nan)
        r0[held[old["at"]]] = old["R0"]
        self.r0 = {h: r0[self.at, j] for j, h in enumerate(u.hs)}
        self.names = sorted({n.split("/")[0] for n in self.F})

    def loss(self, f: np.ndarray, h: int) -> pd.Series:
        ok = self.member & np.isfinite(self.z[h]) & np.isfinite(f)
        return pd.Series((self.z[h][ok] - f[ok]) ** 2).groupby(self.day[ok]).mean()

    def one(self, f: np.ndarray, h: int) -> pd.Series:
        """Squared error of Samsung in returns, as a share of the mean squared deviation from the past mean."""
        ok = self.me & np.isfinite(self.y[h]) & np.isfinite(f)
        return pd.Series((self.y[h] - self.unit[h] * f)[ok] ** 2 / (self.y[h][ok] ** 2).mean(), index=self.day[ok])


def against(R: Real, name: str, f, g, base: str, h: int, split: int) -> dict:
    out = {"variant": name, "against": base, "h": h}
    for who, a, b in (("99", R.loss(f, h), R.loss(g, h)), ("samsung", R.one(f, h), R.one(g, h))):
        if (name.startswith("samsung") and who == "99") or (name == "left_out" and who == "samsung"):
            continue
        a, b = a.align(b, join="inner")
        e = (b - a) / b.mean() if who == "99" else b - a
        early = e.index < split
        lo, hi = ci(e.to_numpy(), h)
        first, last = e[early].mean(), e[~early].mean()
        out |= {f"{who}_gain": e.mean(), f"{who}_lo": lo, f"{who}_hi": hi, f"{who}_first8": first, f"{who}_last9": last, f"{who}_word": word(lo, hi, first, last)}
    return out


def decompose(y: np.ndarray, f: np.ndarray) -> dict:
    c = np.cov(y, f, bias=True)
    b = c[0, 1] / c[1, 1] if c[1, 1] > 0 else np.nan
    mse, base = ((y - f) ** 2).mean(), (y**2).mean()
    return {"n": len(y), "mean_y": y.mean(), "mean_f": f.mean(), "sd_y": y.std(), "sd_f": f.std(), "pearson": np.corrcoef(y, f)[0, 1] if c[1, 1] > 0 else np.nan, "spearman": spearmanr(y, f)[0] if c[1, 1] > 0 else np.nan,
            "slope": b, "intercept": y.mean() - b * f.mean(), "rmse": mse**0.5, "mae": np.abs(y - f).mean(), "r2": 1 - mse / base,
            "loss_bias": ((y.mean() - f.mean()) ** 2 - y.mean() ** 2) / base, "loss_size": c[1, 1] / base, "gain_direction": 2 * c[0, 1] / base,       # r2 = gain_direction - loss_size - loss_bias
            "r2_if_no_bias": (2 * c[0, 1] - c[1, 1]) / base, "r2_if_best_size": (c[0, 1] ** 2 / c[1, 1]) / base if c[1, 1] > 0 else 0.0}


def main() -> None:
    u = dg.setup()
    R, split = Real(u), u.base["window"]["first_test"] + 8 * u.base["window"]["step"]
    zero = np.zeros(len(R.at))
    extra = {f"r0_own/{h}": R.r0[h] for h in u.hs}
    if (ART / "r0.npz").exists():
        q = np.load(ART / "r0.npz")
        place = np.full(len(u.day), np.nan)
        for n in [n for n in q.files if n != "at"]:
            h = int(n.split("/")[1])
            v = place.copy()
            v[q["at"]] = q[n]
            row = u.inp.row[R.at]
            extra[f"samsung_{n}"] = (v[R.at] - u.mean[row, u.hs.index(h)]) / R.unit[h]
    F = R.F | extra
    # -------- lambda from earlier windows
    for m in ("static", "temporal", "linear", "samsung_static", "r0_columns"):
        for h in u.hs:
            for who, on, y in (("pooled", R.member, R.z[h]), ("samsung", R.me, R.z[h])):
                f, lam = F[f"{m}/{h}"].astype(float), np.zeros(len(R.at))
                if m.startswith("samsung") and who == "pooled":
                    continue
                for k in dg.WINDOWS:
                    a = u.base["window"]["first_test"] + k * u.base["window"]["step"]
                    p = on & np.isfinite(y) & (R.day + h < a)
                    lam[R.window == k] = np.clip((y[p] * f[p]).sum() / max((f[p] ** 2).sum(), 1e-12), 0, 1) if k else 0.0
                F[f"{m}*lambda_{who}/{h}" if not m.startswith("samsung") else f"{m}*lambda/{h}"] = f * lam
    names = sorted({n.split("/")[0] for n in F if "#" not in n})
    # -------- scores and pairs of variants
    rows, dec, cm = [], [], []
    for h in u.hs:
        for m in names:
            f = F[f"{m}/{h}"].astype(float)
            ok = R.me & np.isfinite(R.y[h]) & np.isfinite(f) & np.isfinite(R.r0[h])
            for part, on in (("all", ok), ("first8", ok & (R.day < split)), ("last9", ok & (R.day >= split))):
                dec.append({"on": "Samsung, returns", "part": part, "h": h, "variant": m, **decompose(R.y[h][on], (R.unit[h] * f)[on])})
            if not m.startswith("samsung"):
                ok = R.member & np.isfinite(R.z[h]) & np.isfinite(f)
                for part, on in (("all", ok), ("first8", ok & (R.day < split)), ("last9", ok & (R.day >= split))):
                    dec.append({"on": "99 stocks, units of volatility", "part": part, "h": h, "variant": m, **decompose(R.z[h][on], f[on])})
                t = pd.DataFrame({"d": R.day[ok], "y": R.z[h][ok], "f": f[ok]})
                g = t.groupby("d").transform("mean")
                n = len(t)
                cm.append({"h": h, "variant": m, "share_common": (g.y**2).sum() / (t.y**2).sum(), "r2_common": 1 - ((g.y - g.f) ** 2).sum() / (g.y**2).sum(),
                           "r2_own": 1 - (((t.y - g.y) - (t.f - g.f)) ** 2).sum() / ((t.y - g.y) ** 2).sum(), "correlation_common": np.corrcoef(*t.groupby("d")[["y", "f"]].mean().to_numpy().T)[0, 1] if t.f.std() > 0 else np.nan,
                           "correlation_own": np.corrcoef(t.y - g.y, t.f - g.f)[0, 1] if (t.f - g.f).std() > 0 else np.nan, "loss_common": ((g.y - g.f) ** 2 - g.y**2).sum() / (t.y**2).sum(), "loss_own": (((t.y - g.y) - (t.f - g.f)) ** 2 - (t.y - g.y) ** 2).sum() / (t.y**2).sum(), "n": n})
            rows.append(against(R, m, f, zero, "past mean", h, split))
            if m != "static":
                rows.append(against(R, m, f, F[f"static/{h}"].astype(float), "static", h, split))
            if m not in ("r0_own",):
                q = against(R, m, f, R.r0[h], "r0_own", h, split)
                rows.append(q)
        for a, b in (("temporal_mse", "mse"), ("mse_no_decay", "mse"), ("mse_no_decay", "no_decay"), ("samsung_pairs12", "samsung_linear"), ("samsung_static", "samsung_linear"), ("static_GL", "static"), ("samsung_r0_40", "samsung_r0"), ("samsung_r0_no_lambda", "samsung_r0"), ("samsung_r0_columns", "r0_columns")):
            if f"{a}/{h}" in F:
                rows.append(against(R, a, F[f"{a}/{h}"].astype(float), F[f"{b}/{h}"].astype(float), b, h, split))
    t, dec, cm = pd.DataFrame(rows), pd.DataFrame(dec), pd.DataFrame(cm)
    t.to_csv(OUT / "comparisons.csv", index=False), dec.to_csv(OUT / "error_parts.csv", index=False), cm.to_csv(OUT / "common_and_own.csv", index=False)
    # -------- by window
    by = []
    for h in u.hs:
        for m in ("static", "temporal", "linear", "mse", "F3", "r0_own"):
            f = F[f"{m}/{h}"].astype(float)
            for k in dg.WINDOWS:
                ok, a = R.member & np.isfinite(R.z[h]) & (R.window == k), R.me & np.isfinite(R.y[h]) & (R.window == k)
                by.append({"h": h, "variant": m, "window": k, "stocks_r2": 1 - ((R.z[h] - f)[ok] ** 2).sum() / (R.z[h][ok] ** 2).sum(), "samsung_r2": 1 - ((R.y[h] - R.unit[h] * f)[a] ** 2).sum() / (R.y[h][a] ** 2).sum(),
                           "mean_y": R.z[h][ok].mean(), "mean_f": f[ok].mean(), "sd_y": R.z[h][ok].std(), "sd_f": f[ok].std(), "samsung_mean_y": R.z[h][a].mean(), "samsung_mean_f": f[a].mean()})
    pd.DataFrame(by).to_csv(OUT / "by_window.csv", index=False)
    # -------- what each piece of the forecast does
    pc = []
    for m in ("static", "mse", "samsung_static"):
        for h in u.hs:
            f = F[f"{m}/{h}"].astype(float)
            for who, on, y, s in (("99 stocks", R.member, R.z[h], 1.0), ("Samsung", R.me, R.y[h], R.unit[h])):
                if m == "samsung_static" and who != "Samsung":
                    continue
                ok = on & np.isfinite(y)
                for q in ("intercept", "main_s", "main_m", "pair_ss", "pair_sm", "pair_mm"):
                    g = F[f"{m}#{q}/{h}"].astype(float)
                    b = (y[ok] ** 2).sum()
                    e = ((y - s * (f - g)) ** 2 - (y - s * f) ** 2)[ok]
                    d = pd.Series(e).groupby(R.day[ok]).mean() / (pd.Series(y[ok] ** 2).groupby(R.day[ok]).mean().mean())
                    lo, hi = ci(d.to_numpy(), h)
                    alone = 1 - ((y - s * g)[ok] ** 2).sum() / b
                    pc.append({"variant": m, "h": h, "on": who, "piece": q, "size": ((s * g)[ok] ** 2).sum() / b, "gain_of_having_it": d.mean(), "lo": lo, "hi": hi, "first8": d[d.index < split].mean(), "last9": d[d.index >= split].mean(), "r2_alone": alone})
    pd.DataFrame(pc).to_csv(OUT / "pieces.csv", index=False)
    # -------- choice of the penalty
    c = pd.concat([pd.read_parquet(ART / f"curves_{k:02d}.parquet") for k in dg.WINDOWS])
    s = []
    for (m, h, k), g in c.groupby(["variant", "h", "window"]):
        past = g[g["candidate"] == -1]["test"].iloc[0]
        x = g[g["candidate"] >= 0]
        s.append({"variant": m, "h": h, "window": k, "chosen": 1 - g[g["chosen"]]["test"].iloc[0] / past, "best_in_hindsight": 1 - g["test"].min() / past, "worst": 1 - g["test"].max() / past, "strongest_ridge_no_pair": 1 - x[x["candidate"] == 42]["test"].iloc[0] / past,
                  "rank_correlation": spearmanr(x["search"], x["test"])[0], "place_of_chosen": (x["test"] < g[g["chosen"]]["test"].iloc[0]).mean(), "random_choice": 1 - x["test"].mean() / past})
    s = pd.DataFrame(s)
    s.to_csv(OUT / "penalty_choice_windows.csv", index=False)
    s.groupby(["variant", "h"]).mean().drop(columns="window").to_csv(OUT / "penalty_choice.csv")
    fixed = c[(c["variant"] == "static") & (c["candidate"] >= 0)].groupby(["h", "candidate"])["test"].mean().unstack(0)
    past = c[(c["variant"] == "static") & (c["candidate"] == -1)].groupby("h")["test"].mean()
    g = u.rule["global"]
    fixed.index = pd.MultiIndex.from_product([g["l1"], g["l2_over_smallest_that_gives_no_pair"]], names=["ridge", "pair penalty"])
    (1 - fixed / past).to_csv(OUT / "penalty_fixed.csv")
    # -------- terms
    T = pd.concat([pd.read_parquet(ART / f"terms_{k:02d}.parquet") for k in dg.WINDOWS])
    T["pair"] = T["kind"].str.startswith("pair")
    n = [u.names[j] for j in u.f4]
    ij = np.array([(i, j) for i in range(40) for j in range(i + 1, 40)])
    T["name"] = [n[i] if i < 40 else f"{n[ij[i - 40][0]]} x {n[ij[i - 40][1]]}" for i in T["term"]]
    T.groupby(["variant", "h", "kind", "name"]).agg(windows=("coef", "size"), positive=("coef", lambda v: (v > 0).mean()), mean_abs=("coef", lambda v: v.abs().mean()), var=("var", "mean"), gain=("gain", "mean")).reset_index().to_csv(OUT / "terms.csv", index=False)
    w = []
    for (m, h, k), g in T.groupby(["variant", "h", "window"]):
        p, a = g[g["pair"]], g[~g["pair"]]
        o = np.sort(p["var"])[::-1]
        w.append({"variant": m, "h": h, "window": k, "pairs": len(p), "abs_pair": p["coef"].abs().median(), "abs_main": a["coef"].abs().median(), "pairs_for_80_percent": int(np.searchsorted(np.cumsum(o) / o.sum(), 0.8) + 1) if len(o) else 0,
                  "pairs_that_helped": (p["gain"] > 0).mean() if len(p) else np.nan, "sum_pair_var": p["var"].sum(), "sum_main_var": a["var"].sum()})
    pd.DataFrame(w).to_csv(OUT / "terms_windows.csv", index=False)
    # -------- stock by stock against the stock's own R0
    st = []
    for h in u.hs:
        for i in np.unique(u.stock[R.at]):
            ok = (u.stock[R.at] == i) & (R.member | R.me) & np.isfinite(R.z[h]) & np.isfinite(R.r0[h])
            if ok.sum() >= 250:
                y, b = R.z[h][ok], (R.z[h][ok] ** 2).sum()
                st.append({"h": h, "symbol": u.d.store.symbols[i], "samsung": i == u.d.store.target, "chip": bool(u.chip[R.at][ok].any()), "days": int(ok.sum()), "pooled": 1 - ((y - F[f"static/{h}"][ok]) ** 2).sum() / b, "own_r0": 1 - ((y - R.r0[h][ok]) ** 2).sum() / b,
                           "left_out": 1 - np.nansum((y - R.left[h][ok]) ** 2) / np.nansum(np.where(np.isfinite(R.left[h][ok]), y, np.nan) ** 2) if np.isfinite(R.left[h][ok]).any() else np.nan})
    pd.DataFrame(st).to_csv(OUT / "by_stock.csv", index=False)
    lo_rows = []
    for h in u.hs:
        on = np.isfinite(R.left[h])
        f = np.where(on, F[f"static/{h}"], np.nan)
        lo_rows.append(against(R, "left_out", R.left[h], f, "static, stock seen", h, split) | {"left_out_vs_past": 1 - R.loss(R.left[h], h).mean() / R.loss(np.where(on, 0.0, np.nan), h).mean(), "seen_vs_past": 1 - R.loss(f, h).mean() / R.loss(np.where(on, 0.0, np.nan), h).mean()})
    pd.DataFrame(lo_rows).to_csv(OUT / "left_out.csv", index=False)
    # -------- weights of days, drift of the columns, choices
    pd.DataFrame([{"window": k, "h": h, **{a: b for a, b in L[f"weights/{h}"].items() if a != "eigen_G"}, **{f"{m}_{a}": b for m, v in L[f"weights/{h}"]["eigen_G"].items() for a, b in v.items()}} for k, L in R.log.items() for h in u.hs]).to_csv(OUT / "loss_weights.csv", index=False)
    pd.concat([pd.DataFrame({"window": k, "h": h, **L[f"drift/{h}"]}) for k, L in R.log.items() for h in u.hs]).to_csv(OUT / "column_drift.csv", index=False)
    pd.DataFrame([{"window": k, "variant": a.split("/")[0], "h": int(a.split("/")[1]), **{x: y for x, y in v.items() if not isinstance(y, (list, dict))}} for k, L in R.log.items() for a, v in L.items() if a.split("/")[0] not in ("drift", "weights")]).to_csv(OUT / "choices.csv", index=False)
    # -------- LightGBM on the same rows as static
    if (ART / "lgbm.npz").exists():
        q, lg = np.load(ART / "lgbm.npz"), []
        for h in u.hs:
            v = np.full(len(u.day), np.nan)
            for k in (0, 4, 8, 12, 16):
                v[q[f"{k}/at"]] = q[f"{k}/{h}"]
            v = v[R.at]
            on = np.isfinite(v)
            for m in ("lgbm", "static", "linear", "r0_own", "temporal"):
                f = v if m == "lgbm" else np.where(on, F[f"{m}/{h}"], np.nan).astype(float)
                lg.append(against(R, m, f, np.where(on, 0.0, np.nan), "past mean, 5 windows", h, split))
        pd.DataFrame(lg).to_csv(OUT / "lgbm.csv", index=False)


if __name__ == "__main__":
    main()
    print("written to", OUT)
