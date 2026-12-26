"""Common factors and stock residuals on the 20 / 50 stock panel (STDF-SPEC §6).

Labels, losses and forecasts are [stocks, days]; stock 0 is Samsung. A factor is one realized return per day and session.
It enters only as a label: forecasts use the factor FORECAST made at the origin, never the factor that was realized.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.evaluation.portfolio import LIMIT
from src.tchin.hr.core import Setting, eta_for, select
from src.tchin.hr.panel import Work, levels, partial, pooled, scales
from src.tchin.ra.shortcuts import MARKET, SECTOR, TARGET, anchor, shortcuts, standardize
from src.tchin.stdf.data import Data, session_targets

SEMI = ("005930", "000660")


@dataclass
class Panel:
    symbols: list[str]
    raw: np.ndarray          # [A, n, 15] the R0 inputs of every stock
    ret_sd_obs: np.ndarray   # [A, n]
    y: dict[str, np.ndarray]
    rank: np.ndarray
    unseen: np.ndarray
    names: list[str]


def session_labels(open_: np.ndarray, close: np.ndarray, clean_cc: np.ndarray) -> dict[str, np.ndarray]:
    """D from the open and close of one day (no split can fall inside), CC from the cleaned returns, N as their difference."""
    # REQ: STDF-SPEC-§2.1 (one price definition), STDF-SPEC-§3 (corporate actions)
    d = session_targets(open_, close)["D"]
    d = np.where(np.abs(d) > LIMIT, np.nan, d)
    n = clean_cc - d
    n = np.where(np.abs(n) > LIMIT, np.nan, n)
    oo = np.full(len(d), np.nan)
    oo[:-1] = d[:-1] + n[1:]
    return {"CC": np.where(np.isfinite(clean_cc), clean_cc, np.nan), "N": n, "D": d, "OO": oo}


def load(d: Data, max_rank: int) -> Panel:
    """Members by past traded value per year, delisted names included until they stop."""
    # REQ: STDF-SPEC-§6.3 (past membership, 20/50 stocks on panel_v2)
    c = d.cfg["panel"]
    ranks = pd.read_parquet(Path(c["root"]) / "ranks.parquet")
    keep = set(ranks.loc[ranks["rank_train"] <= max_rank, "symbol"]) | {SEMI[1]}
    symbols = [SEMI[0], *sorted(keep - {SEMI[0]})]
    own = pd.read_parquet(Path(c["root"]) / "own.parquet", columns=["trade_date", "symbol", TARGET, TARGET + "__mask", "y_h1"])
    parts = dict(tuple(own[own["symbol"].isin(symbols)].groupby("symbol")))
    n, years, first = d.n, d.dates.year.to_numpy(), ranks["year"].min()
    shared = d.frame[[k for k in (SECTOR, SECTOR + "__mask", MARKET, MARKET + "__mask") if k in d.frame]].reset_index(drop=True)
    new_days = ~d.dates.isin(own["trade_date"])  # a day the panel does not have: no one-day return ends or starts there
    raw, ret, rank = [], [], np.full((len(symbols), n), np.inf)
    y = {k: np.full((len(symbols), n), np.nan) for k in d.cfg["targets"]}
    for i, s in enumerate(symbols):
        if s == SEMI[0]:
            f = d.frame[[TARGET, TARGET + "__mask"]].reset_index(drop=True)
        else:
            q = parts[s].set_index("trade_date").reindex(d.dates)
            f = q[[TARGET, TARGET + "__mask"]].reset_index(drop=True)
            f[TARGET + "__mask"] = f[TARGET + "__mask"].fillna(1)
            px = pd.read_parquet(Path(c["raw"]) / f"{s}.parquet").set_index("trade_date").reindex(d.dates)
            good = (px["volume"] > 0) & (px["open"] > 0) & (px["close"] > 0)
            cc = q["y_h1"].to_numpy(float).copy()
            cc[new_days] = np.nan
            cc[:-1][new_days[1:]] = np.nan
            got = session_labels(px["open"].where(good).to_numpy(float), px["close"].where(good).to_numpy(float), cc)
            for k in y:
                y[k][i] = got[k]
        raw.append(shortcuts(pd.concat([f, shared], axis=1), [*f.columns, *shared.columns]).to_numpy(float))
        lost = (f[TARGET + "__mask"] > 0) | f[TARGET].isna()
        ret.append(f[TARGET].where(~lost).to_numpy(float))
        started = np.cumsum(~lost.to_numpy()) >= d.cfg["lookback"] - 1
        for r in ranks[(ranks["symbol"] == s) & ranks["rank_train"].notna()].itertuples():
            rank[i, (years == r.year) & started] = r.rank_train
    rank[0] = np.where((np.arange(n) >= d.cfg["lookback"] - 1) & (years >= first), 0, np.inf)
    for k in y:
        y[k][0] = d.y[k]
    return Panel(symbols, np.stack(raw), np.stack(ret), y, rank, np.zeros_like(rank, bool), d.names["close"])


def day_mean(a: np.ndarray, who: np.ndarray) -> np.ndarray:
    k = (who & np.isfinite(a)).sum(0)
    return np.where(k >= 1, np.where(who & np.isfinite(a), a, 0).sum(0) / np.maximum(k, 1), np.nan)


def factors(p: Panel, member: np.ndarray, y: np.ndarray, kind: str, kospi: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(series [q, n], which [A, 2]): the distinct factor series and the two that belong to each stock."""
    # REQ: STDF-SPEC-§6.1 (peer factor without the target as control of the common factor)
    a, b = (p.symbols.index(s) for s in SEMI)
    others = member.copy()
    others[[a, b]] = False
    both = np.zeros_like(member)
    both[[a, b]] = True
    peer = day_mean(y, both)
    market = {"loo": day_mean(y, others), "common": day_mean(y, member), "kospi": kospi}[kind]
    which = np.tile([0, 1], (len(y), 1))
    if kind == "common":
        return np.stack([market, peer]), which
    which[a, 1], which[b, 1] = 2, 3
    return np.stack([market, peer, y[b], y[a]]), which


def exposures(y: np.ndarray, f: np.ndarray, which: np.ndarray, h: int, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """(beta [A, n, 2], inverse factor moments): ridge on the last ``exposure_days`` origins whose labels are known on day t."""
    # REQ: STDF-SPEC-§6.1 (past exposure only, also inside the training rows)
    c, n = cfg["panel"], y.shape[1]
    x = f[which]                                  # [A, 2, n]
    ok = np.isfinite(y) & np.isfinite(x).all(1)
    x, t = np.where(ok[:, None], x, 0.0), np.where(ok, y, 0.0)

    def past(a: np.ndarray) -> np.ndarray:
        s = np.concatenate([np.zeros((*a.shape[:-1], 1)), np.cumsum(a, -1)], -1)
        hi = np.maximum(np.arange(n) - h + 1, 0)  # rows s <= t - h
        return s[..., hi] - s[..., np.maximum(hi - c["exposure_days"], 0)]

    k = past(ok.astype(float))
    g = np.moveaxis(past(x[:, :, None] * x[:, None]), -1, 1)
    r = np.moveaxis(past(x * t[:, None]), -1, 1)
    pen = c["exposure_ridge"] * np.trace(g, axis1=2, axis2=3)[..., None, None] / 2 * np.eye(2)
    inv = np.linalg.inv(g + pen + 1e-12 * np.eye(2))
    beta = np.einsum("atij,atj->ati", inv, r)
    few = k < c["exposure_min"]
    beta[few], inv[few] = (1.0, 0.0), np.nan     # a new stock moves one for one with the market
    return beta, inv


def factor_inputs(d: Data, cc: np.ndarray) -> np.ndarray:
    """What is known at the close of day t: 1/5/20-day KOSPI and SOX returns and those of the two common factors."""
    x = d.x["close"]
    at = [i for i, c in enumerate(d.names["close"]) if c.startswith(("sector_", "market_"))]
    own = []
    for f in cc[:2]:
        r = pd.Series(np.append(np.nan, f[:-1]))  # the return that ended on day t
        own += [r.rolling(w, min_periods=1).sum().to_numpy() for w in (1, 5, 20)]
    return np.column_stack([x[:, at], *own])


def trials(kind: str, cfg: dict) -> list[Setting]:
    c = cfg["panel"]
    if kind == "direct":
        return [Setting("z", "ridge", a, size=(15, 1, 0, -a)) for a in cfg["ridge_grid"]]
    if kind == "direct-partial":
        return [Setting("z", "partial", a, own, (15, 2, 0, -own, -a)) for a, own in c["partial"]]
    rest = [(a, None) for a in c["pooled_alphas"]] if kind == "F0" else [tuple(q) for q in c["partial"]]
    return [Setting(m, "partial" if own else "ridge", 1e9 if a is None else a, own or 1.0,
                    ((12 if m == "ridge" else 0) + (15 if a else 0), 2 if own else 1, 0, -(own or 0), -(a or 1e9)))
            for m in c["factor_models"] for a, own in rest]


def walk(d: Data, wk: Work, y: np.ndarray, h: int, kind: str, fac: tuple | None = None, z_f: np.ndarray | None = None) -> dict:
    """Full predictions c [trials, A, n] and their parts. ``fac``: result of ``factors`` for this session."""
    # REQ: STDF-SPEC-§6.2 (each factor label once a day, every day weight one), STDF-SPEC-§6.3
    cfg, (A, n), ss = d.cfg, y.shape, trials(kind, d.cfg)
    member, out = wk.member, {"settings": ss, "rows": 0}
    if fac is None:
        target, common = y, None
    else:
        f, which = fac
        beta, inv = exposures(y, f, which, h, cfg)
        moved = np.einsum("atk,akt->at", beta, f[which])
        target = y - moved                       # realized factors build the residual LABEL only
        common = {m: np.full((len(f), n), np.nan) for m in cfg["panel"]["factor_models"]}
        out |= {"beta": beta, "inv": inv, "f": f, "which": which, "factor_coef": {}}
    lvl = levels(target, h, d.hr)
    e = np.stack([t - np.nan_to_num(anchor(t, h, cfg["anchor_min_labels"])) for t in target])
    ok = member & np.isfinite(e)
    resid = np.full((len(ss), A, n), np.nan, np.float32)
    for v in d.starts:
        t = slice(v, min(v + 250, n))
        if fac is not None:
            for j, s in enumerate(f):
                common["mean"][j, t] = m = np.nanmean(s[: v - h])
                g = s - anchor(s, h, cfg["anchor_min_labels"])
                rows = np.flatnonzero(np.isfinite(g[: v - h]))
                rows = rows[rows >= cfg["lookback"] - 1]
                zf = standardize(z_f, slice(cfg["lookback"] - 1, v))
                if len(rows) >= cfg["grid"]["min_rows"]:
                    b = np.linalg.solve(zf[rows].T @ zf[rows] / len(rows) + np.eye(zf.shape[1]), zf[rows].T @ g[rows] / len(rows))
                    common["ridge"][j, t] = m + zf[t] @ b
                    out["factor_coef"].setdefault(v, []).append(b)
        tr = ok.copy()
        tr[:, v - h:] = False
        if tr.any(0).sum() < cfg["grid"]["min_rows"]:
            continue
        s = scales(e, member & np.isfinite(e), v, h, cfg["panel"]["scale_floor"])
        who, day = np.nonzero(tr)
        w, z = (1 / tr.sum(0).clip(1))[day], wk.z(v)
        x, r, z_out = z[who, day], e[who, day] / s[who], z[:, t]
        alone = [q.alpha for q in ss if q.solver == "ridge"]
        both = list(dict.fromkeys((q.alpha, q.l1_ratio) for q in ss if q.solver == "partial"))
        fits = {(q, 1.0): np.einsum("and,d->an", z_out, b) for q, b in zip(alone, pooled(x, r, w, alone), strict=True)} if alone else {}
        if both:
            for key, (b, own) in zip(both, partial(x, r, w, who, A, both), strict=True):
                fits[key] = np.einsum("and,ad->an", z_out, b + own)
        for i, q in enumerate(ss):
            resid[i][:, t] = lvl[:, t] + (0.0 if q.alpha >= 1e9 else fits[q.alpha, q.l1_ratio] * s[:, None])
        out["rows"] = len(who)
    out["resid"] = resid
    if fac is None:
        return out | {"c": resid}
    part = {m: np.einsum("atk,akt->at", beta, g[which]) for m, g in common.items()}
    return out | {"common": common, "factor_part": part, "c": np.stack([part[q.design] + resid[i] for i, q in enumerate(ss)]).astype(np.float32)}


def finish(d: Data, wk: Work, c: np.ndarray, ss: list[Setting], y: np.ndarray, h: int, lvl: np.ndarray) -> dict:
    """The protocol of core.serve on day-level mean losses of all members: total-return loss, one setting and lambda."""
    # REQ: STDF-SPEC-§6.2 (choice by total-return loss), STDF-SPEC-§6.3 (all stocks of a day together)
    cfg, n = d.hr, y.shape[1]
    sig = np.full(y.shape, np.nan)
    for v in d.starts:
        sig[:, v:v + 250] = scales(y - lvl, wk.member & np.isfinite(y - lvl), v, h, cfg["panel"]["scale_floor"])[:, None]
    see = wk.member & np.isfinite(y) & np.isfinite(lvl)
    mean = lambda a: day_mean(a, see)  # noqa: E731
    e, D = (y - lvl) / sig, (c - lvl) / sig
    e2, b2 = np.stack([mean((e - q) ** 2) for q in D]), mean(e ** 2)
    mu, back = lvl.copy(), 750
    lam, choice = np.zeros(len(d.starts)), np.full(len(d.starts), -1)
    default = int(np.argmin([abs(np.log(q.alpha) - np.log(cfg["fixed_alpha"])) for q in ss]))
    for k, v in enumerate(d.starts):
        t = slice(v, min(v + 250, n))
        if not np.isfinite(e2[:, t]).any():
            continue
        i = choice[k] = select(e2, b2, h, v - back, cfg, cfg["selection"]["primary"], default, [q.size for q in ss])
        if v - back < d.starts[0] or not np.isfinite(e2[i, v - back:v - h]).any():
            continue
        num, sq = mean(e * D[i])[v - back:v - h], mean(D[i] ** 2)[v - back:v - h]
        good = np.isfinite(num) & np.isfinite(sq)
        den = sq[good].sum() + eta_for(np.sqrt(sq[good]), h)
        lam[k] = np.clip(num[good].sum() / den, 0, 1) if den > 0 else 0.0
        if lam[k] > 0:
            step = np.nan_to_num(c[i][:, t] - lvl[:, t])
            mu[:, t] += lam[k] * step
    return {"mu": mu, "lam": lam, "choice": choice, "sig": sig, "see": see}
