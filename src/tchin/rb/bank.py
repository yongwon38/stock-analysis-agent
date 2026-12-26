"""Relational feature bank (RB-SPEC §3). Row t uses values known at the KRX close of day t only.

US values on row t are those of the last session confirmed by then (the snapshot is joined as of the cutoff); a day
without a new US session is missing, never a zero return. Lags count aligned KRX rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.ra.shortcuts import TARGET, rolling
from src.tchin.stdf.data import Data, lag_inputs

US = {"nvda", "nasdaq100", "sp500", "sox", "mu", "vix", "vix_level"}


def cum(x: np.ndarray, w: int) -> np.ndarray:
    return rolling(x, w, "sum", 1)


def shift(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    out[k:] = x[: len(x) - k]
    return out


def beta(y: np.ndarray, x: np.ndarray, c: dict, gap: int, days: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(intercept, slope) of y on x over ``days`` rows that end ``gap`` rows before t; ridge as a share of the x variance."""
    # REQ: RB-SPEC-§3.1 (the measured interval is not in the exposure window)
    both = np.isfinite(y) & np.isfinite(x)
    a, b = pd.Series(np.where(both, y, np.nan)), pd.Series(np.where(both, x, np.nan))
    r = dict(window=days or c["days"], min_periods=c["min_short"] if days else c["min"])
    ma, mb = a.rolling(**r).mean(), b.rolling(**r).mean()
    s = ((a * b).rolling(**r).mean() - ma * mb) / (((b * b).rolling(**r).mean() - mb * mb) * (1 + c["ridge"])).clip(lower=1e-12)
    return shift((ma - s * mb).to_numpy(), gap), shift(s.to_numpy(), gap)


def corr(a: np.ndarray, b: np.ndarray, w: int, least: int) -> np.ndarray:
    both = np.isfinite(a) & np.isfinite(b)
    a, b = (pd.Series(np.where(both, q, np.nan)) for q in (a, b))
    return a.rolling(w, min_periods=least).corr(b).clip(-1, 1).replace([np.inf, -np.inf], np.nan).to_numpy()


def shrink_corr(r: np.ndarray, ref: np.ndarray, starts: list[int], w: int) -> tuple[np.ndarray, dict]:
    """(1 - omega) r + omega ref. omega of a block: least squares of the next window's correlation, known before the block."""
    # REQ: RB-SPEC-§3.3 (weights from training rows only)
    dev, nxt = r - ref, np.append(r[w:], np.full(w, np.nan)) - ref
    out, omega = r.copy(), {}
    for i, v in enumerate(starts):
        a, b = dev[: v - w], nxt[: v - w]
        ok = np.isfinite(a) & np.isfinite(b)
        keep = float(np.clip((a[ok] @ b[ok]) / max(a[ok] @ a[ok], 1e-12), 0, 1)) if ok.sum() >= 250 else 1.0
        t = slice(v if i else 0, starts[i + 1] if i + 1 < len(starts) else len(r))
        out[t] = keep * r[t] + (1 - keep) * ref[t]
        omega[v] = 1 - keep
    return out, omega


def peer_basket(d: Data) -> np.ndarray:
    """Equal-weight return of the Korean semiconductor makers without Samsung. The industry names are those of today."""
    c = d.cfg["panel"]
    q = pd.read_parquet(c["industries"]).drop_duplicates("symbol").set_index("symbol")["industry"].astype(str)
    names = set(q.index[q.str.contains("반도체")]) - {"005930"}
    own = pd.read_parquet(Path(c["root"]) / "own.parquet", columns=["trade_date", "symbol", TARGET, TARGET + "__mask"])
    own = own[own["symbol"].isin(names) & (own[TARGET + "__mask"] == 0)]
    return own.groupby("trade_date")[TARGET].mean().reindex(d.dates).to_numpy(float)


@dataclass
class Bank:
    x: dict[str, np.ndarray]                     # feature sets, raw units
    names: dict[str, list[str]]
    prim: dict[str, np.ndarray]                  # inputs of the products
    lineage: list[dict] = field(default_factory=list)
    omega: dict = field(default_factory=dict)


def sources(d: Data) -> dict[str, np.ndarray]:
    return {**d.series, "peer": peer_basket(d)}


def build(s: dict[str, np.ndarray], cfg: dict, starts: list[int]) -> Bank:
    """All families from the daily series ``s``. Pure function of the values, so a changed input changes every feature it feeds."""
    c = cfg["bank"]
    b, hs, bc = Bank({}, {}, {}), c["horizons"], c["beta"]
    got: dict[str, dict[str, np.ndarray]] = {}

    def put(fam: str, name: str, x: np.ndarray, src: list[str], first: int, last: int = 0, rule: str = "") -> None:
        got.setdefault(fam, {})[name] = np.where(np.isfinite(x), x, np.nan)
        us = [q in US for q in src]
        b.lineage.append({"family": fam, "feature_id": name, "sources": "+".join(src), "window_start_lag": first, "window_end_lag": last,
                          "aligned": "as-of proxy" if any(us) and not all(us) else "same exchange", "rule": rule})

    # REQ: RB-SPEC-§3.1 (A), both formulas
    for name, (i, j) in c["relations"].items():
        for h in hs:
            put("A", f"{name}_{h}d", cum(s[i], h) - cum(s[j], h), [i, j], h - 1, rule="R_i - R_j")
            put("A-beta", f"{name}_beta_{h}d", cum(s[i], h) - beta(s[i], s[j], bc, h)[1] * cum(s[j], h), [i, j], bc["days"] + h - 1,
                rule="R_i - beta(past) R_j")
    for i in ("hynix", "peer", "nvda", "nasdaq100", "sp500"):  # the returns inside A that R0 does not have
        for h in hs:
            put("A-raw", f"{i}_{h}d", cum(s[i], h), [i], h - 1, rule="cumulative return")
    # REQ: RB-SPEC-§3.2 (B): windows and single days are different features
    for i in c["lag_series"]:
        w = np.zeros((len(c["lag_bins"]), c["lag_bins"][-1][1] + 1))
        for k, (p, q) in enumerate(c["lag_bins"]):
            w[k, p:q + 1] = 1
        u = lag_inputs(s[i][:, None], w)[:, 0]
        for k, (p, q) in enumerate(c["lag_bins"]):
            put("B", f"{i}_mean_{p}_{q}", u[:, k], [i], q, p, "mean of observed days")
        for k in c["lag_exact"]:
            put("B-exact", f"{i}_lag{k}", shift(s[i], k), [i], k, k, "single day")
        for h in hs:
            put("B-cum", f"{i}_{h}d", cum(s[i], h), [i], h - 1, rule="cumulative return")
    # REQ: RB-SPEC-§3.3 (C)
    q = c["corr"]
    ss = s["samsung"]
    vol = {k: rolling(s[k], 20, "std", 15) for k in ("samsung", "kospi", "hynix")}
    for fam in ("C", "C-shrunk"):
        for k in ("hynix", "kospi", "sox"):
            short, long = corr(ss, s[k], q["short"], q["min_short"]), corr(ss, s[k], q["long"], q["min_long"])
            if fam == "C-shrunk":
                short, b.omega[k] = shrink_corr(short, corr(ss, s[k], 250, 120), starts, q["short"])
            put(fam, f"drho_ss_{k}", short - long, ["samsung", k], q["long"] - 1, rule="corr 20 - corr 60")
        for k in (1, 5):
            put(fam, f"lead_sox_ss_{k}", corr(shift(s["sox"], k), ss, q["long"], q["min_long"]), ["sox", "samsung"], q["long"] - 1 + k, rule=f"corr 60 at lag {k}")
        put(fam, "dbeta_ss_kospi", beta(ss, s["kospi"], bc, 0, 60)[1] - beta(ss, s["kospi"], bc, 0)[1], ["samsung", "kospi"], 119, rule="beta 60 - beta 120")
        for k in ("kospi", "hynix"):
            put(fam, f"relvol_ss_{k}", np.log(np.maximum(vol["samsung"], 1e-4) / np.maximum(vol[k], 1e-4)), ["samsung", k], 19, rule="log volatility ratio, 20 days")
            r = cum(ss, 20) - cum(s[k], 20)
            m = pd.Series(shift(r, 1)).rolling(250, min_periods=120)
            put(fam, f"spread_z_ss_{k}", (r - m.mean().to_numpy()) / np.maximum(m.std(ddof=0).to_numpy(), 1e-4), ["samsung", k], 269, rule="z of the 20-day relative return")
    # REQ: RB-SPEC-§3.4 (D): residual given the realized benchmark return, not a forecast innovation
    for name, (i, j) in c["shocks"].items():
        a0, b0 = beta(s[i], s[j], bc, 1)
        e = s[i] - a0 - b0 * s[j]
        sd = shift(rolling(e, c["shock_vol_days"], "std", 30), 1)
        put("D", name, e / np.maximum(sd, 1e-4), [i, j], bc["days"] + c["shock_vol_days"], rule="factor-adjusted residual / past volatility")
    for i in ("nvda", "nasdaq100", "sp500", "mu", "hynix"):
        put("D-raw", f"{i}_1d", s[i], [i], 0, rule="one-day return")
    # REQ: RB-SPEC-§3.5 (E): volume beside the prices; flows are added by evaluate.py from their own snapshot
    for k in ("samsung_volume", "hynix_volume"):
        for h in hs:
            put("E-volume", f"{k}_{h}d", cum(s[k], h), [k], h - 1, rule="cumulative log volume change")
    b.x = {k: np.column_stack(list(v.values())) for k, v in got.items()}
    b.names = {k: list(v) for k, v in got.items()}
    vix, own = pd.Series(s["vix_level"]), pd.Series(np.log(np.maximum(vol["samsung"], 1e-4)))
    b.prim = {k: s[k] for k in ("samsung", "hynix", "kospi", "sox", "nvda", "mu", "usd_krw", "wti", "gold", "vix")}
    b.prim |= {"shock_nvda": got["D"]["shock_nvda"], "drho_ss_sox": got["C"]["drho_ss_sox"], "own_vol": own.to_numpy(),
               "own_dvol": (own - np.log(np.maximum(rolling(ss, 60, "std", 45), 1e-4))).to_numpy(),
               "vix_level": np.log(vix / vix.rolling(250, min_periods=60).median()).to_numpy()}
    b.prim |= {k: s[c["relations"][k][0]] - s[c["relations"][k][1]] for k in ("rel_ss_kospi", "rel_sox_market", "rel_ss_skh")}
    return b
