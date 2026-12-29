"""Tables of FD-GL-CHIN from the saved forecasts (no training).  python -m experiments.fd_gl_chin.analyse --stage 1|2

Stage 1 writes only stage_1_scores.csv and stage_1_comparisons.csv; stage 2 writes everything.
gain = share of the squared error of the PAST MEAN that is saved, on the same days (99 stocks: mean of the stocks of a day, then of the days).
"""
# REQ: SPEC-§8.1-06, SPEC-§8.1-07, PAPER-§7.2-04, PAPER-§7.2-05
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from experiments.gl_chin_diagnosis import diagnose as dg
from experiments.gl_chin_diagnosis.analyse import decompose
from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.gl import run_fd_gl as rg

OUT, ART = rg.OUT, rg.ART
SAVED = {"static": "static", "static_no_pairs": "linear", "static_12_pairs": "pairs12"}      # static = 40 columns, 780 pairs
N_BOOT = 5000


class Scores:
    def __init__(self, s: rg.Setup, stage: int):
        u, q = s.u, np.load(ART / f"final_{stage}.npz")
        self.s, self.u, self.hs = s, u, u.hs
        self.at, self.F = q["at"], {n: q[n].astype(float) for n in q.files if n != "at"}
        old = [np.load(dg.ART / f"real_{k:02d}.npz") for k in rg.WINDOWS]
        a = np.concatenate([o["at"] for o in old])
        order = np.argsort(a)
        place = order[np.searchsorted(a, self.at, sorter=order)]
        assert np.array_equal(a[place], self.at) and len(a) == len(self.at)
        for n, m in SAVED.items():
            for h in u.hs:
                self.F[f"{n}/A/{h}"] = np.concatenate([o[f"{m}/{h}"] for o in old])[place].astype(float)
        self.saved_m1 = {h: np.concatenate([o[f"only_stock_columns/{h}"] for o in old])[place] for h in u.hs}
        self.day, w = u.day[self.at], u.base["window"]
        self.window = (self.day - w["first_test"]) // w["step"]
        self.member, self.me, self.stock = u.member[self.at], u.samsung[self.at], u.stock[self.at]
        self.z = {h: u.z[self.at, j] for j, h in enumerate(u.hs)}
        self.y = {h: (s.y - s.mean)[self.at, j] for j, h in enumerate(u.hs)}                  # own return - own past mean
        self.unit = {h: s.unit[self.at, j] for j, h in enumerate(u.hs)}

    def rows(self, who: str, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rows, label, unit of the forecast)"""
        on = (self.member & np.isfinite(self.z[h])) if who == "99 stocks" else (self.me & np.isfinite(self.y[h]))
        i = np.flatnonzero(on)
        return i, (self.z if who == "99 stocks" else self.y)[h][i], (np.ones(len(i)) if who == "99 stocks" else self.unit[h][i])

    def loss(self, f: np.ndarray, who: str, h: int) -> pd.Series:
        i, y, unit = self.rows(who, h)
        return pd.Series((y - unit * f[i]) ** 2).groupby(self.day[i]).mean()

    def compare(self, a: str, b: str | None, who: str, h: int, family: int | None = None) -> dict:
        """a against b (None = past mean): positive = a has the smaller error."""
        zero = self.loss(np.zeros(len(self.at)), who, h)
        la, lb = self.loss(self.F[f"{a}/{h}"], who, h), zero if b is None else self.loss(self.F[f"{b}/{h}"], who, h)
        e, k = (lb - la) / zero.mean(), (zero.index.to_numpy() - self.u.base["window"]["first_test"]) // self.u.base["window"]["step"]
        x, block = e.to_numpy(), max(20, 2 * h)
        lo, hi = block_bootstrap_ci(x, block, n_boot=N_BOOT)
        out = {"model": a, "against": b or "past mean", "on": who, "h": h, "gain": x.mean(), "lo": lo, "hi": hi, "first8": x[k < 8].mean(), "last9": x[k >= 8].mean(), "without_window_0": x[k > 0].mean()}
        lo, hi = block_bootstrap_ci(x[k > 0], block, n_boot=N_BOOT)
        out |= {"without_window_0_lo": lo, "without_window_0_hi": hi, "windows_better": int(sum(x[k == q].mean() > 0 for q in range(17)))}
        if family:
            lo, hi = block_bootstrap_ci(x, block, n_boot=N_BOOT, alpha=0.05 / family)
            out |= {"family": family, "family_lo": lo, "family_hi": hi}
        return out


def scores(S: Scores, names: list[str]) -> pd.DataFrame:
    rows = []
    for who in ("99 stocks", "Samsung"):
        for h in S.hs:
            i, y, unit = S.rows(who, h)
            k = S.window[i]
            zero = S.loss(np.zeros(len(S.at)), who, h)
            kd = (zero.index.to_numpy() - S.u.base["window"]["first_test"]) // S.u.base["window"]["step"]
            for m in ["past mean", *names]:
                f = np.zeros(len(S.at)) if m == "past mean" else S.F[f"{m}/{h}"]
                loss = S.loss(f, who, h)
                each = [loss[kd == q].mean() / zero[kd == q].mean() - 1 for q in range(17)]
                for part, on, d in (("all", k >= 0, kd >= 0), ("first8", k < 8, kd < 8), ("last9", k >= 8, kd >= 8), ("without_window_0", k > 0, kd > 0)):
                    with np.errstate(all="ignore"):
                        q = decompose(y[on], (unit * f[i])[on]) if m != "past mean" else {"n": int(on.sum()), "sd_y": y[on].std(), "sd_f": 0.0, "mae": np.abs(y[on]).mean()}
                    q["rows_r2"] = q.pop("r2", 0.0)                                            # every row alike; r2 below follows the rule of the judgement
                    rows.append({"on": who, "h": h, "model": m, "part": part, "r2": 1 - loss[d].mean() / zero[d].mean(), "mse": loss[d].mean(), **q, "rmse": loss[d].mean() ** 0.5,
                                 "worst_window": int(np.argmax(each)), "worst_window_loss": max(each)})
    return pd.DataFrame(rows)


def by_window(S: Scores, names: list[str]) -> pd.DataFrame:
    rows = []
    for who in ("99 stocks", "Samsung"):
        for h in S.hs:
            zero = S.loss(np.zeros(len(S.at)), who, h)
            k = (zero.index.to_numpy() - S.u.base["window"]["first_test"]) // S.u.base["window"]["step"]
            i, _, unit = S.rows(who, h)
            for m in names:
                e = S.loss(S.F[f"{m}/{h}"], who, h)
                for q in range(17):
                    d = zero.index[k == q]
                    rows.append({"on": who, "h": h, "model": m, "window": q, "from": S.u.d.dates[d.min()].date(), "to": S.u.d.dates[d.max()].date(), "r2": 1 - e[k == q].mean() / zero[k == q].mean(), "sd_f": (unit * S.F[f"{m}/{h}"][i])[S.window[i] == q].std()})
    return pd.DataFrame(rows)


def by_stock(S: Scores, names: list[str]) -> pd.DataFrame:
    rows, sym = [], S.u.d.store.symbols
    for h in S.hs:
        ok = (S.member | S.me) & np.isfinite(S.z[h])
        t = pd.DataFrame({"i": S.stock[ok], "past mean": S.z[h][ok] ** 2, **{m: (S.z[h][ok] - S.F[f"{m}/{h}"][ok]) ** 2 for m in names}})
        g, n = t.groupby("i").mean(), t.groupby("i").size()
        for i in g.index[n >= 250]:
            rows.append({"h": h, "symbol": sym[i], "samsung": i == S.u.d.store.target, "days": int(n[i]), **{m: 1 - g.loc[i, m] / g.loc[i, "past mean"] for m in names}})
    return pd.DataFrame(rows)


def parts(S: Scores) -> pd.DataFrame:
    """The forecast is a sum: what each part saves alone, and what the two parts cost or save together (exact, all rows of a day alike)."""
    two = {"M4": ("market_shrunk", "M3"), "M4_full": ("market_full", "M3"), "M5": ("market_shrunk", "M5_stock_part"), "M6": ("M0", "M6_part")}
    rows = []
    for who in ("99 stocks", "Samsung"):
        for h in S.hs:
            zero = S.loss(np.zeros(len(S.at)), who, h).mean()
            for m, (a, b) in two.items():
                for w in rg.WAYS:
                    if f"{m}/{w}/{h}" in S.F:
                        v = {n: 1 - S.loss(S.F[f"{n}/{w}/{h}"], who, h).mean() / zero for n in (m, a, b)}
                        rows.append({"on": who, "h": h, "way": w, "model": m, "first_part": a, "second_part": b, "together": v[m], "first_alone": v[a], "second_alone": v[b], "overlap": v[m] - v[a] - v[b]})
    return pd.DataFrame(rows)


def common(S: Scores, names: list[str]) -> pd.DataFrame:
    """Error split into the mean of the stocks of a day and the rest (days alike)."""
    rows = []
    for h in S.hs:
        i, y, _ = S.rows("99 stocks", h)
        g = pd.Series(S.day[i])
        mean = lambda v: pd.Series(v).groupby(g).transform("mean").to_numpy()  # noqa: E731, B023
        days = lambda v: pd.Series(v).groupby(g).mean().mean()  # noqa: E731, B023
        yc, base = mean(y), days(y**2)
        for m in names:
            f = S.F[f"{m}/{h}"][i]
            fc = mean(f)
            rows.append({"h": h, "model": m, "common_gain": (days(yc**2) - days((yc - fc) ** 2)) / base, "own_gain": (days((y - yc) ** 2) - days((y - yc - f + fc) ** 2)) / base, "common_share_of_label": days(yc**2) / base})
    return pd.DataFrame(rows)


def kospi(S: Scores) -> pd.DataFrame:
    """The market model on KOSPI itself, one row a day, log returns."""
    s, rows, d0 = S.s, [], S.u.base["window"]["first_test"]
    lam = pd.read_csv(OUT / "lambda_1.csv")
    for j, h in enumerate(S.hs):
        m, um = (s.ym - s.mm)[d0:, j], s.um[d0:, j]
        k = np.arange(len(m)) // 250
        for w in rg.WAYS:
            f = np.concatenate([np.load(ART / f"market_{q:02d}.npz")[f"{w}/{h}"] for q in rg.WINDOWS]).astype(float) * um
            lm = lam[(lam["way"] == w) & (lam["h"] == h)].sort_values("window")["lambda_m"].to_numpy()[k]
            for n, v in (("full", f), ("shrunk", lm * f)):
                ok = np.isfinite(m)
                e = (m[ok] ** 2 - (m - v)[ok] ** 2) / (m[ok] ** 2).mean()
                lo, hi = block_bootstrap_ci(e, max(20, 2 * h), n_boot=N_BOOT)
                rows.append({"h": h, "way": w, "forecast": n, "days": int(ok.sum()), "r2": e.mean(), "lo": lo, "hi": hi, "first8": e[k[ok] < 8].mean(), "last9": e[k[ok] >= 8].mean(), "without_window_0": e[k[ok] > 0].mean(), "mean_lambda": lm.mean()})
    return pd.DataFrame(rows)


def choices() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(penalties and number of pairs, Jaccard of the pairs of neighbouring windows, group strengths of M5, seconds and memory)"""
    pick, var, res, sets = [], [], [], {}
    for tag in ("one", "m3", "market", "pooled", "resid"):
        for k in rg.WINDOWS:
            f = ART / f"{tag}_{k:02d}.json"
            if not f.exists():
                continue
            j = json.loads(f.read_text(encoding="utf-8"))
            res.append({"part": tag, "window": k, "seconds": j["seconds"], "gpu_gib": j["gpu_gib"]})
            for n, v in j["log"].items():
                if n.startswith("loss"):
                    continue
                m, w, h = n.split("/") if tag != "market" else ("market", *n.split("/"))
                if tag == "pooled":
                    r = {"way": w, "h": int(h), "window": k, "past_mean": v["past_mean"], "pairs": len(v["pairs"]), "fraction": v["fraction"]}
                    g = ["own_returns", "volatility_gap", "macro_sensitivity", "index_sensitivity", "pairs", "intercept"]
                    r |= {f"ridge_{a}": b for a, b in zip(g, v["ridge"], strict=False)} | {f"sector_{a}": b for a, b in zip(g, v["sector_variance"], strict=True)} | {f"stock_{a}": b for a, b in zip(g, v["stock_variance"], strict=True)}
                    var.append(r | {a: v.get(a) for a in ("error_global", "error_without_corrections", "error_all")})
                else:
                    pick.append({"model": m, "way": w, "h": int(h), "window": k, "past_mean": v["past_mean"], "ridge": v.get("ridge", v.get("alpha")), "fraction": v.get("fraction"), "pairs": len(v.get("pairs", []))})
                if "pairs" in v:
                    sets[m, w, int(h), k] = set() if v["past_mean"] else set(v["pairs"])
    jac = []
    for (m, w, h, k), a in sets.items():
        b = sets.get((m, w, h, k + 1))
        if b is not None:
            jac.append({"model": m, "way": w, "h": h, "window": k, "pairs": len(a), "pairs_next": len(b), "jaccard": len(a & b) / len(a | b) if a | b else np.nan})
    return pd.DataFrame(pick), pd.DataFrame(jac), pd.DataFrame(var), pd.DataFrame(res)


def success(c: pd.DataFrame, models: list[str]) -> dict:
    """The four criteria of the plan, model by model; way A (the main judgement)."""
    out = {}
    for m in models:
        a, r = c[c["model"] == f"{m}/A"], {}
        one = a[(a["on"] == "99 stocks") & (a["h"] == 1)].set_index("against").loc[["past mean", "static/A"]]
        r["1"] = bool((one["family_lo"] > 0).all() and (one["first8"] > 0).all() and (one["last9"] > 0).all())
        sam = a[(a["on"] == "Samsung") & (a["against"] == "M0/A")]
        good = sam[(sam["first8"] > 0) & (sam["last9"] > 0)]["h"].tolist()
        r |= {"2": len(good) >= 2, "2_horizons": good}
        main = pd.concat([one[one["gain"] > 0], sam[sam["gain"] > 0]])
        r |= {"3": bool(len(main) and (main["without_window_0"] > 0).all()), "3_improvements": len(main), "3_kept": int((main["without_window_0"] > 0).sum())}
        out[m] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    n = ap.parse_args().stage
    s = rg.Setup(torch.device("cpu"))
    S, r = Scores(s, n), s.rule["judgement"]["families"]
    for h in S.hs:
        print("M1 against the saved only_stock_columns, days", h, float(np.abs(S.F[f"M1/A/{h}"] - S.saved_m1[h]).max()))
    models = [m for m in ("M1", "M2", "M3", "M4", "M5", "M6") if f"{m}/A/1" in S.F]
    keys = [x for x in dict.fromkeys(k.rsplit("/", 1)[0] for k in S.F) if x != "M0/B"]
    t = scores(S, keys)
    c = []
    for who in ("99 stocks", "Samsung"):
        for h in S.hs:
            for m in models:
                for w in rg.WAYS:
                    main_test = w == "A" and who == "99 stocks" and h == 1
                    c.append(S.compare(f"{m}/{w}", None, who, h, r["main"] if main_test else None))
                    c.append(S.compare(f"{m}/{w}", "static/A", who, h, r["main"] if main_test else None))
                    c.append(S.compare(f"{m}/{w}", "M0/A", who, h, r["samsung"] if w == "A" and who == "Samsung" else None))
                c.append(S.compare(f"{m}/B", f"{m}/A", who, h))
            for a, b in s.rule["judgement"]["steps"]:
                if a in models and [a, b] != ["M6", "M0"]:
                    c += [S.compare(f"{a}/{w}", f"{b}/{w}", who, h, r["steps"] if w == "A" and who == "99 stocks" else None) for w in rg.WAYS]
            c += [S.compare(m, None, who, h) for m in ["M0/A", *(f"{x}/A" for x in SAVED)] + [f"{x}/{w}" for x in ("market_full", "market_shrunk", "M4_full") for w in rg.WAYS]]
            c += [S.compare(f"{m}/A", "static/A", who, h) for m in ("static_no_pairs", "static_12_pairs")]
            for a, b in (("M5", "M5_G"), ("M5_GS", "M5_G"), ("M5_G", "M4"), ("M6_full", "M0")):
                if f"{a}/A/{h}" in S.F:
                    c += [S.compare(f"{a}/{w}", f"{b}/A" if b == "M0" else f"{b}/{w}", who, h) for w in rg.WAYS]
    c = pd.DataFrame(c)
    if "M6" in models:                                                                     # M6 - M0 on the 99 stocks belongs to the 15 steps
        q = (c["model"] == "M6/A") & (c["against"] == "M0/A") & (c["on"] == "99 stocks")
        for i in c.index[q]:
            x = S.compare("M6/A", "M0/A", "99 stocks", int(c.loc[i, "h"]), r["steps"])
            c.loc[i, ["family", "family_lo", "family_hi"]] = [x["family"], x["family_lo"], x["family_hi"]]
    name = "stage_1_" if n == 1 else ""
    t.to_csv(OUT / f"{name}scores.csv", index=False)
    c.to_csv(OUT / f"{name}comparisons.csv", index=False)
    kospi(S).to_csv(OUT / "kospi.csv", index=False)
    if n == 2:
        short = [f"{m}/{w}" for m in models for w in rg.WAYS] + ["M0/A", *(f"{m}/A" for m in SAVED)]
        by_window(S, [*short, "market_full/A", "market_shrunk/A"]).to_csv(OUT / "by_window.csv", index=False)
        by_stock(S, short).to_csv(OUT / "by_stock.csv", index=False)
        parts(S).to_csv(OUT / "error_by_component.csv", index=False)
        common(S, short).to_csv(OUT / "common_and_own.csv", index=False)
        for f, v in zip(("penalties", "jaccard", "group_strengths", "resources"), choices(), strict=True):
            v.to_csv(OUT / f"{f}.csv", index=False)
        q = success(c, models)
        (OUT / "success.json").write_text(json.dumps(q, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(q, indent=1))
    pd.set_option("display.width", 220, "display.max_rows", 400)
    p = t[t["part"] == "all"].pivot(index="model", columns=["on", "h"], values="r2") * 100
    print(p.round(3).to_string())
    show = c.copy()
    show[["gain", "lo", "hi", "first8", "last9", "without_window_0", "family_lo", "family_hi"]] *= 100
    print(show[show["model"].str.endswith("/A")].drop(columns=["without_window_0_lo", "without_window_0_hi", "family"]).round(3).to_string())
    print((pd.read_csv(OUT / "kospi.csv")).round(4).to_string())


if __name__ == "__main__":
    main()
