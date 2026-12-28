"""Diagnosis of GL-CHIN (experiments/gl_chin_diagnosis/rules.yaml). Changes no model and no saved result.

    python -m experiments.gl_chin_diagnosis.diagnose --time        seconds of one window
    python -m experiments.gl_chin_diagnosis.diagnose --real        variants on realized returns
    python -m experiments.gl_chin_diagnosis.diagnose --planted     planted signals
    python -m experiments.gl_chin_diagnosis.diagnose --other       R0 procedure on the 40 columns, LightGBM, latent values of the encoder, first encoder
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.tchin.gl import chin40 as ch
from src.tchin.gl import fd
from src.tchin.gl import run as g1
from src.tchin.gl import run_derived as rd
from src.tchin.gl import run_full as fu
from src.tchin.gl import sense as se

OUT = Path("experiments/gl_chin_diagnosis")
ART, WINDOWS = OUT / "artifacts", range(17)
RULE = rd.read(OUT / "rules.yaml")
SHOCKS = ["usd_krw", "dxy", "jpy_krw", "ust_10y", "ust_2y10y", "vix", "wti", "gold", "copper", "kospi", "sp500", "sox"]
WIDE = [100.0, 300.0, 1000.0, 3000.0]


def setup() -> rd.Setup:
    rule = rd.read(rd.CONFIG)
    given = rd.read(rule["given"])
    u = rd.Setup(rule, given, fu.full_base(rd.read(fu.CONFIG), rd.read(given["base"])))
    assert u.d.dates[-1] == pd.Timestamp("2024-12-18")
    u.f4 = u.columns("F4")
    u.market = np.array([n.startswith("shock_") or n in ("vix_level", *u.parts["regime"]) for n in (u.names[j] for j in u.f4)])
    return u


def add_r0_columns(u: rd.Setup) -> None:
    """The 15 inputs of R0 for every stock, as further columns."""
    s, n, mask = u.d.store, len(u.d.dates), f"{se.P}_close__ret__mask"
    cols = ("index_sox_close__ret", "index_kospi_close__ret")
    f = pd.read_parquet("data/clean/s0_v4/dataset.parquet", columns=["trade_date", *(c + q for c in cols for q in ("", "__mask"))]).set_index("trade_date").reindex(u.d.dates)
    seen = {c: np.where(f[c + "__mask"].to_numpy(float) > 0, np.nan, f[c].to_numpy(float)) for c in cols}
    ret = s.own[f"{se.P}_close__ret"].to_numpy(float)
    if mask in s.own:
        ret = np.where(s.own[mask].to_numpy(float) > 0, np.nan, ret)
    ret, out = ret[u.inp.row], np.full((len(u.day), 15), np.nan, np.float32)
    for i in np.unique(u.stock):
        r = np.flatnonzero(u.stock == i)
        a = np.full(n, np.nan)
        a[u.day[r]] = ret[r]
        out[r] = fd.r0_inputs(a, seen)[u.day[r]]
    u.r0_at = list(range(len(u.names), len(u.names) + 15))
    u.names = u.names + [f"r0_{i}" for i in range(15)]
    u.x = {h: np.column_stack([x, out]) for h, x in u.x.items()}
    u.r0_x = out


# ------------------------------------------------------------------ one window


def retune(P: rd.Problem, gls: bool = True, decay: bool = True, who: str = "pool", without: np.ndarray | None = None) -> rd.Problem:
    """The same window with another loss or other training rows."""
    u, Q, n = P.u, copy.copy(P), len(P.u.d.dates)
    Q.mask, Q.part, Q.split, Q.x, Q.log = dict(P.mask), {}, {}, dict(P.x), {k: dict(v) for k, v in P.log.items()}
    if who == "samsung" or without is not None:
        search = u.base["window"]["search"]
        masks, ok = g1.label_masks(n, P.start, search, [P.h]), np.isfinite(P.label)
        take = u.samsung[P.row] if who == "samsung" else u.member[P.row] & ~np.isin(u.stock[P.row], without)
        Q.mask, Q.x = {p: ok & take & masks[p][P.day, 0] for p in masks}, {}
    for p in ("fit", "refit"):
        m, t = Q.mask[p], (u.time(P.first[p]) if decay else np.ones(n))[P.day]
        g = np.where(m, t / np.maximum(np.bincount(P.day[m], minlength=n), 1)[P.day], 0.0)
        own, common = P.split[p]
        if who == "samsung" or not gls:
            own, common = own + common, 0.0
        Q.split[p] = own, common
        om = se.omega(own, common, torch.bincount(P.D[torch.as_tensor(m, device=P.device)], minlength=n)).float()
        Q.part[p] = ch.Part(P.Y, torch.as_tensor(g / g.sum(), device=P.device, dtype=torch.float32), P.D, om, P.h)
    Q.at = torch.as_tensor(np.flatnonzero(Q.mask["search"]), device=P.device)
    return Q


def every(P, p: str) -> torch.Tensor:
    f = torch.zeros(len(P.near), dtype=torch.bool, device=P.device)
    f[torch.as_tensor(P.use, device=P.device)[torch.as_tensor(P.mask[p], device=P.device)]] = True
    return f


def smooth(x: torch.Tensor, half: float = 5.0, days: int = 60) -> torch.Tensor:
    w = 2.0 ** (-torch.arange(days, device=x.device, dtype=x.dtype) / half)
    wide = torch.nn.functional.pad(x.T[:, None], (days - 1, 0))
    return torch.nn.functional.conv1d(wide, (w / w.sum()).flip(0)[None, None])[:, 0].T


def inputs(P, p: str, cols, kind: str = "plain") -> torch.Tensor:
    """[rows, columns] with sd 1 on the training rows."""
    used, fit = torch.as_tensor(P.use, device=P.device), torch.as_tensor(P.mask[p], device=P.device)
    x = P.scaled(p, cols)
    unit = lambda z: (z - z[fit].mean(0)) / z[fit].std(0).clamp(min=1e-6)  # noqa: E731
    z = ch.encode(x[used][:, :, None], torch.ones((x.shape[1], 1), device=P.device), fit)
    if kind == "plain":
        return z
    if kind == "splines":
        return torch.cat([z, ch.paths(x, 60, 6, every(P, p))[used][:, :, 1:].flatten(1)], 1)
    e = unit(smooth(x)[used])
    return e if kind == "ewma" else torch.cat([z, e], 1)


def fit(P, cols, pairs, kind: str = "plain", more_ridge=()) -> dict:
    """The procedure of run_derived.Problem.fit for a static model with given columns and pairs; also the solution of every penalty of the grid."""
    g, h = P.u.rule["global"], P.h
    l1, fr = [*g["l1"], *more_ridge], g["l2_over_smallest_that_gives_no_pair"] if pairs.shape[1] else [1.0]
    y, day = P.Y[P.at].double(), P.D[P.at]
    out = {}
    for p in ("fit", "refit"):
        z = inputs(P, p, cols, kind)
        G, b, m, my, noise = ch.moments(z, pairs, P.part[p])
        B = ch.solve(G, b, noise, z.shape[1], l1, fr)[0].flatten(1)
        if p == "fit":
            E = torch.cat([y[:, None], y[:, None] - P.predict(z, pairs, B, m, my, P.at)], 1)
            plain, adj = se.day_errors(E, day, *P.split["fit"])
            best, zero = se.choose(plain[:, 1:], adj[:, 1:], h), se.choose(plain, adj, h) == 0
            out["search"] = plain.mean(0).cpu().numpy()
    return out | {"z": z, "B": B, "best": best, "zero": bool(zero), "m": m, "my": float(my), "l1": l1[best // len(fr)], "fraction": fr[best % len(fr)], "pairs": pairs}


def test_rows(P) -> np.ndarray:
    return np.flatnonzero(P.day >= P.start)


def forecast(P, r: dict, every_penalty: bool = False) -> np.ndarray:
    at = torch.as_tensor(test_rows(P), device=P.device)
    f = P.predict(r["z"], r["pairs"], r["B"] if every_penalty else r["B"][:, [r["best"]]], r["m"], r["my"], at).cpu().numpy()
    return f if every_penalty else f[:, 0] * (0.0 if r["zero"] else 1.0)


def day_error(P, f: np.ndarray) -> np.ndarray:
    """[candidates] error of the 99 stocks on the test days."""
    at = test_rows(P)
    y, ok = P.label[at], np.isfinite(P.label[at]) & P.u.member[P.row[at]]
    e = pd.DataFrame((y[ok, None] - f[ok]) ** 2).groupby(P.day[at][ok]).mean()
    return e.mean().to_numpy()


def pair_sets(u, dev) -> dict:
    n, c = [u.names[j] for j in u.f4], len(u.f4)
    full = torch.triu_indices(c, c, 1, device=dev)
    mk = torch.as_tensor(u.market, device=dev)
    return {"all": full, "none": full[:, :0], "no_mm": full[:, ~(mk[full[0]] & mk[full[1]])],
            "12": torch.tensor([[n.index(f"sens_{s}") for s in SHOCKS], [n.index(f"shock_{s}") for s in SHOCKS]], device=dev)}



def pieces(P, r: dict, market: np.ndarray) -> dict:
    """Forecast of the test rows split into intercept, main effects and pairs of stock-wide (s) and market-wide (m) columns."""
    at = torch.as_tensor(test_rows(P), device=P.device)
    b = r["B"][:, r["best"]] * (0.0 if r["zero"] else 1.0)
    X = (ch.design(r["z"][at], r["pairs"]).double() - r["m"]) * b
    c = len(market)
    k = market[r["pairs"].cpu().numpy()].sum(0)
    kind = np.concatenate([np.where(market, "main_m", "main_s"), np.array(["pair_ss", "pair_sm", "pair_mm"])[k]])
    f = {"intercept": np.full(len(at), 0.0 if r["zero"] else r["my"])}
    f |= {q: X[:, torch.as_tensor(kind == q, device=P.device)].sum(1).cpu().numpy() for q in ("main_s", "main_m", "pair_ss", "pair_sm", "pair_mm")}
    at_np = test_rows(P)
    who = torch.as_tensor(P.u.member[P.row[at_np]] & np.isfinite(P.label[at_np]), device=P.device)
    y, on = torch.as_tensor(np.nan_to_num(P.label[at_np]), device=P.device), torch.nonzero(b)[:, 0]
    X = X[who][:, on]
    stat = pd.DataFrame({"term": on.cpu().numpy(), "coef": b[on].cpu().numpy(), "var": X.var(0).cpu().numpy(), "gain": (2 * X * y[who][:, None] - X**2).mean(0).cpu().numpy()})
    stat["kind"], stat["c"] = kind[stat["term"]], c
    return {"f": f, "terms": stat}


def local_only(P, r: dict) -> np.ndarray:
    """Global + Local (no Sector): the correction of run_derived.Problem.layers for Samsung on top of Global."""
    c, b = r["z"].shape[1], r["B"][:, r["best"]] * (0.0 if r["zero"] else 1.0)
    keep = torch.nonzero(b[c:])[:, 0]
    mean, coef = torch.cat([r["m"][:c], r["m"][c:][keep]]), torch.cat([b[:c], b[c:][keep]]).cpu().numpy()
    base = 0.0 if r["zero"] else r["my"]
    x = lambda q: (ch.design(r["z"][torch.as_tensor(q, device=P.device)], r["pairs"][:, keep]).double() - mean).cpu().numpy()  # noqa: E731
    q, v = P.own_past["local"], None
    v = x(q)
    d, info = ch.correction(v, P.label[q] - base - v @ coef, P.day[q], P.u.time(P.start)[P.day[q]], P.h)
    at = test_rows(P)
    f = base + x(at) @ coef
    return np.where(P.u.samsung[P.row[at]], f + d[0] + x(at) @ d[1:], f), info


def real_window(u, k: int, dev, clock: dict | None = None) -> None:
    file = ART / f"real_{k:02d}.npz"
    if file.exists():
        return
    names, F, log, terms, curves = [u.names[j] for j in u.f4], {}, {}, [], []
    S = pair_sets(u, dev)
    tick = lambda n, t: clock.__setitem__(n, clock.get(n, 0) + time.perf_counter() - t) if clock is not None else None  # noqa: E731
    for j, h in enumerate(u.hs):
        t = time.perf_counter()
        P = rd.Problem(u, k, h, u.z[:, j], dev)
        tick("problem", t)
        mse, flat, both, sam = retune(P, gls=False), retune(P, decay=False), retune(P, False, False), retune(P, who="samsung")
        without = lambda drop: [q for q in u.f4 if u.names[q] not in drop]  # noqa: E731
        tri = lambda c: torch.triu_indices(c, c, 1, device=dev)  # noqa: E731
        stock = [q for q, m in zip(u.f4, u.market, strict=True) if not m]
        todo = {"static": (P, u.f4, S["all"]), "linear": (P, u.f4, S["none"]), "pairs12": (P, u.f4, S["12"]), "no_market_pairs": (P, u.f4, S["no_mm"]),
                "only_stock_columns": (P, stock, tri(len(stock))), "mse": (mse, u.f4, S["all"]), "no_decay": (flat, u.f4, S["all"]), "mse_no_decay": (both, u.f4, S["all"]),
                "wide_ridge": (P, u.f4, S["all"], "plain", WIDE), "ewma": (P, u.f4, S["all"], "ewma"), "static_plus_ewma": (P, u.f4, S["all"], "both"),
                "static_plus_splines": (P, u.f4, S["all"], "splines"), "F3": (P, without(u.parts["regime"]), tri(37)),
                **{f"no_{n}": (P, without([n]), tri(39)) for n in u.parts["regime"]}, "r0_columns": (P, u.r0_at, S["none"]),
                "samsung_static": (sam, u.f4, S["all"]), "samsung_pairs12": (sam, u.f4, S["12"]), "samsung_linear": (sam, u.f4, S["none"]), "samsung_r0_columns": (sam, u.r0_at, S["none"])}
        for name, a in todo.items():
            t = time.perf_counter()
            r = fit(*a)
            F[f"{name}/{h}"] = forecast(a[0], r).astype(np.float32)
            log[f"{name}/{h}"] = {"l1": r["l1"], "fraction": r["fraction"], "zero": r["zero"], "intercept": r["my"], "pairs": int((r["B"][len(a[1]) if len(a) < 4 or a[3] in ("plain", "ewma") else r["z"].shape[1]:, r["best"]] != 0).sum())}
            if name in ("static", "mse", "samsung_static"):
                if name != "samsung_static":
                    curves.append(pd.DataFrame({"variant": name, "h": h, "window": k, "candidate": range(-1, r["B"].shape[1]), "search": r["search"], "test": day_error(P, np.column_stack([np.zeros(len(F[f"{name}/{h}"])), forecast(P, r, True)])),
                                                "chosen": np.arange(-1, r["B"].shape[1]) == (-1 if r["zero"] else r["best"])}))
                q = pieces(a[0], r, u.market)
                F |= {f"{name}#{n}/{h}": v.astype(np.float32) for n, v in q["f"].items()}
                terms.append(q["terms"].assign(variant=name, h=h, window=k))
            if name == "static":
                f, info = local_only(P, r)
                F[f"static_GL/{h}"], log[f"static_GL/{h}"] = f.astype(np.float32), info
                # test values of the columns in units of the training rows
                at, fitrows = test_rows(P), torch.as_tensor(P.mask["refit"], device=dev)
                own = torch.as_tensor(u.member[P.row[at]], device=dev)
                zt = r["z"][torch.as_tensor(at, device=dev)][own]
                log[f"drift/{h}"] = {"name": names, "mean": zt.mean(0).tolist(), "sd": zt.std(0).tolist(), "outside": ((zt < r["z"][fitrows].amin(0) + 1e-4) | (zt > r["z"][fitrows].amax(0) - 1e-4)).float().mean(0).tolist()}
                w, om = P.part["refit"].w, P.part["refit"].om
                byday = torch.bincount(P.D, weights=w.double(), minlength=len(om))
                byday = byday[byday > 0].cpu().numpy()
                last = lambda d: float(byday[-d:].sum())  # noqa: E731, B023
                log[f"weights/{h}"] = {"days": len(byday), "effective_days": float(byday.sum() ** 2 / (byday**2).sum()), "last_1y": last(250), "last_3y": last(750), "last_5y": last(1250),
                                       "own": P.split["refit"][0], "common": P.split["refit"][1], "day_weight": float(om[P.D[fitrows]].median()), "eigen_G": eigen(P, r)}
            del r
            tick(name, t)
        t = time.perf_counter()
        for name, Q in (("temporal", P), ("temporal_mse", mse)):
            v = Q.fit(u.f4, True, True)["temporal"]
            F[f"{name}/{h}"], F[f"{name}_GSL/{h}"] = v["f"]["G"].astype(np.float32), v["f"]["GSL"].astype(np.float32)
            log[f"{name}/{h}"] = {q: v["log"][q] for q in ("l1", "l2_fraction", "past_mean", "encoder_share", "encoders_moved", "search_gain", "pairs")}
        tick("temporal x2", t)
        if k % 4 == 0:
            t = time.perf_counter()
            codes = np.unique(u.stock[u.member])
            f = np.full(len(test_rows(P)), np.nan)
            for part in range(4):
                Q = retune(P, without=codes[part::4])
                here = np.isin(u.stock[P.row[test_rows(P)]], codes[part::4])
                f[here] = forecast(Q, fit(Q, u.f4, S["all"]))[here]
            F[f"left_out/{h}"] = f.astype(np.float32)
            tick("left out", t)
        rows = P.row[test_rows(P)]
    ART.mkdir(parents=True, exist_ok=True)
    pd.concat(terms).to_parquet(ART / f"terms_{k:02d}.parquet")
    pd.concat(curves).to_parquet(ART / f"curves_{k:02d}.parquet")
    (ART / f"real_{k:02d}.json").write_text(json.dumps(log), encoding="utf-8")
    np.savez_compressed(file, at=rows, **F)


def eigen(P, r: dict) -> dict:
    """Condition of the normal equations of the main effects, with GLS and with mse weights; share of the information on market-wide columns."""
    z, none, out = r["z"][:, : len(P.u.f4)], r["pairs"][:, :0], {}
    for n, Q in (("gls", P), ("mse", retune(P, gls=False))):
        G = ch.moments(z, none, Q.part["refit"])[0]
        e = torch.linalg.eigvalsh(G)
        d = torch.diagonal(G).cpu().numpy()
        out[n] = {"largest": float(e[-1]), "smallest": float(e[0]), "condition": float(e[-1] / e[0].clamp(min=1e-12)), "diagonal_stock": float(d[~P.u.market].mean()), "diagonal_market": float(d[P.u.market].mean())}
    return out


# ------------------------------------------------------------------ planted signals


def lagged(u, col: np.ndarray, a: int, b: int) -> np.ndarray:
    """Mean of the days t-b .. t-a. Rows of a stock are consecutive days; the first 59 rows are never used."""
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(col.astype(float)))])
    t = np.arange(len(col))
    return (c[np.maximum(t - a + 1, 0)] - c[np.maximum(t - b, 0)]) / (b - a + 1)


def plant(u, signal: str, draw: int, size: float) -> tuple[np.ndarray, np.ndarray, dict]:
    n, h, share = len(u.d.dates), 5, 0.25
    rng = np.random.default_rng([draw, 2028])
    ok = (u.member | u.samsung) & np.isfinite(u.z[:, u.hs.index(h)])
    old = ok & u.member & (u.day < u.base["window"]["first_test"])
    e = np.cumsum(np.sqrt(1 - share) * rng.standard_normal((n + h, len(u.d.store.symbols))) + np.sqrt(share) * rng.standard_normal((n + h, 1)), 0)
    noise = ((e[h:] - e[:-h]) / np.sqrt(h))[u.day, u.stock]
    noise = noise / noise[old].std()
    x = lambda c: np.nan_to_num(u.x[h][:, u.names.index(c)].astype(float))  # noqa: E731
    std = lambda v: (np.clip(v, *np.quantile(v[old], [0.005, 0.995])) - np.clip(v, *np.quantile(v[old], [0.005, 0.995]))[old].mean()) / np.clip(v, *np.quantile(v[old], [0.005, 0.995]))[old].std()  # noqa: E731
    parts = {}
    if signal == "S0":
        return np.where(ok, noise, np.nan), np.where(ok, 0.0, np.nan), parts
    if signal.startswith("S1"):
        v = x("gap5")
    elif signal.startswith("S2"):
        v = x("sens_usd_krw") * x("shock_usd_krw")
    elif signal == "S3a":
        v = lagged(u, x("volume60"), 5, 19)
    elif signal == "S3b":
        v = lagged(u, x("ret1"), 5, 9)
    elif signal == "S4":
        v = lagged(u, x("shock_sox"), 5, 9) * std(x("vol20"))
    elif signal == "S5":
        s = x("spread_level")
        v = x("gap5") * np.where(s > np.median(s[old]), 1.0, -1.0)
    elif signal == "S6a":
        v = std(x("gap5")) * np.random.default_rng([draw, 6]).standard_normal(len(u.d.store.symbols))[u.stock]
    elif signal == "S6b":
        v = std(x("gap5")) * (u.chip | u.samsung)
    elif signal == "S7":
        parts = {"own": std(x("gap5")), "common": std(x("shock_sox"))}
        v = parts["own"] + parts["common"]
    v = std(v) if signal != "S6b" else v / v[old].std()
    v = np.sqrt(size) * v
    return np.where(ok, v + np.sqrt(1 - size) * noise, np.nan), np.where(ok, v, np.nan), parts


TRUE = {"S1": {"gap5"}, "S2": {"shock_usd_krw x sens_usd_krw"}, "S4": {"vol20 x shock_sox"}, "S5": {"gap5 x spread_level"}}


def planted(u, dev, draws, windows, signals, tag: str) -> pd.DataFrame:
    rows, wrong, none = [], [], torch.zeros((2, 0), dtype=torch.long, device=dev)
    names, S = [u.names[j] for j in u.f4], pair_sets(u, dev)
    label_of = np.array([f"{names[i]} x {names[j]}" for i, j in S["all"].T.tolist()])
    for signal, size in signals:
        for draw in draws:
            y, s, parts = plant(u, signal, draw, size)
            for k in windows:
                P = rd.Problem(u, k, 5, y, dev)
                M = retune(P, gls=False)
                a, b = P.fit(u.f4, True, True), M.fit(u.f4, True, False)
                res = {"linear": P.fit(u.f4, False, False)["static"], "static": a["static"], "temporal": a["temporal"], "static_mse": b["static"]}
                at = P.row[test_rows(P)]
                t, on = s[at], u.member[at] & np.isfinite(s[at])
                todo = {m: r["f"] for m, r in res.items()}
                if draw == draws[0] and signal != "S0":                       # what the form can hold: the label is the planted part itself
                    C = rd.Problem(u, k, 5, s, dev)
                    C = retune(C, gls=False)
                    for m, pairs in (("ceiling_linear", none), ("ceiling_pairs", S["all"])):
                        z = inputs(C, "refit", u.f4)
                        G, q, mx, my, _ = ch.moments(z, pairs, C.part["refit"])
                        B = torch.linalg.solve(G + 1e-4 * torch.eye(len(G), dtype=G.dtype, device=dev), q)
                        todo[m] = {"G": C.predict(z, pairs, B[:, None], mx, my, torch.as_tensor(test_rows(C), device=dev))[:, 0].cpu().numpy()}
                day = u.day[at]
                for m, f in todo.items():
                    for who, step, ok in (("99 stocks", "G", on), ("Samsung", "GSL", u.samsung[at] & np.isfinite(t)), ("sector", "GS", u.chip[at] & on)):
                        if step in f:
                            q = {"signal": signal, "size": size, "draw": draw, "window": k, "model": m, "on": who, "miss": ((t - f[step])[ok] ** 2).sum(), "s2": (t[ok] ** 2).sum(), "f2": (f[step][ok] ** 2).sum(), "y2": (y[at][ok] ** 2).sum()}
                            if who == "99 stocks":                              # movement shared by the day and the rest
                                v = pd.DataFrame({"t": t[ok], "f": f[step][ok]}).groupby(day[ok]).transform("mean")
                                q |= {"miss_common": ((v.t - v.f) ** 2).sum(), "s2_common": (v.t**2).sum(), "miss_own": (((t[ok] - v.t) - (f[step][ok] - v.f)) ** 2).sum(), "s2_own": ((t[ok] - v.t) ** 2).sum()}
                            rows.append(q)
                for m, r in res.items():
                    tab = pd.DataFrame(r["table"]).iloc[1:]
                    pr = tab[tab["name"].str.contains(" x ")]
                    want = TRUE.get(signal[:2], set())
                    c = pr["Global"].abs()
                    wrong.append({"signal": signal, "size": size, "draw": draw, "window": k, "model": m, "pairs": len(pr), "wrong_share": float(c[~pr["name"].isin(want)].sum() / c.sum()) if len(pr) and c.sum() > 0 else np.nan, "found": bool(pr["name"].isin(want).any()),
                                  "true_first": bool(len(pr) and pr["name"].iloc[int(c.to_numpy().argmax())] in want), "zero": r["log"]["past_mean"], "encoder_share": r["log"]["encoder_share"], "names": "|".join(pr["name"])})
        print(signal, size, flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"planted_windows{tag}.csv", index=False)
    pd.DataFrame(wrong).to_csv(OUT / f"planted_pairs{tag}.csv", index=False)
    assert len(label_of) == 780
    return pd.DataFrame(rows)


SIGNALS = [("S0", 0.0), *((s, 0.01) for s in ("S1", "S2", "S3a", "S3b", "S4", "S5", "S6a", "S6b", "S7")), ("S1", 0.003), ("S2", 0.003), ("S1", 0.001), ("S2", 0.001)]


def main() -> None:
    from src.tchin.models.baselines.deep import resolve_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("time", "real", "planted", "other"):
        ap.add_argument(f"--{a}", action="store_true")
    a = ap.parse_args()
    dev, t = resolve_device(), time.perf_counter()
    u = setup()
    add_r0_columns(u)
    print("set up", round(time.perf_counter() - t), "s", flush=True)
    if a.time:
        clock, t = {}, time.perf_counter()
        real_window(u, 16, dev, clock)
        print("window 16, all variants, 3 horizons", round(time.perf_counter() - t), "s", {k: round(v, 1) for k, v in clock.items()}, flush=True)
        q, old = np.load(ART / "real_16.npz"), np.load(rd.OUT / "artifacts/window_16.npz")
        assert (q["at"] == old["at"]).all()
        print({h: [float(np.abs(q[f"{m}/{h}"] - old[f"{n}/G/{h}"]).max()) for m, n in (("static", "static_F4"), ("temporal", "temporal_F4"), ("linear", "linear_F4"), ("F3", "static_F3"))] for h in u.hs}, "largest difference from the saved forecasts")
        t = time.perf_counter()
        planted(u, dev, [41], [16], SIGNALS[:3], "_time")
        print("3 planted problems, window 16", round(time.perf_counter() - t), "s")
    if a.real:
        for k in WINDOWS:
            t = time.perf_counter()
            real_window(u, k, dev)
            print("window", k, round(time.perf_counter() - t), "s", flush=True)
    if a.planted:
        planted(u, dev, RULE["planted"]["draws"], RULE["planted"]["windows"], SIGNALS, "")
    if a.other:
        from experiments.gl_chin_diagnosis import other
        other.run(u, dev)


if __name__ == "__main__":
    main()
