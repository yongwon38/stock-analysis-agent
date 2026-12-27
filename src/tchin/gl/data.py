"""Inputs and targets of the GL-CHIN test (configs/gl_chin.yaml).

Rows are (stock, day) of ``PanelStore``. The stock's own columns and the means of its peers are "own" inputs; the market
series are the same for every stock of a day.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.evaluation import portfolio as pf
from src.tchin.hr.pick import SAMSUNG
from src.tchin.hr.relative import forward_return, relative
from src.tchin.model.temporal_basis import GroupLayout
from src.tchin.train.fit_panel import PanelStore, load_store
from src.tchin.train.run_p0 import own_columns

RET, DVOL, RV20 = "kr_005930_close__ret", "kr_005930_volume__dvol", "kr_005930__rv20"
PEER_SOURCE = {"ret": RET, "dvol": DVOL, "rv20": RV20}
VOLUME = "kr_005930_volume"


@dataclass
class Data:
    store: PanelStore          # own holds the peer columns too
    dates: pd.DatetimeIndex
    day_x: pd.DataFrame        # [n, 24] raw market series
    layout: GroupLayout        # own + peers, then market
    market: pf.Market
    member: np.ndarray         # [n, S] of market.symbols, Samsung included
    live: np.ndarray
    col: np.ndarray            # [N] column of the row's stock in ``market``, -1 outside
    sd: np.ndarray             # [N] past daily sd
    ret: np.ndarray            # [n, S] open t+1 to open t+1+hold

    def rows(self, a: np.ndarray) -> np.ndarray:
        """[n, S] values at the store rows; NaN for stocks outside the panel."""
        return np.where(self.col >= 0, a[self.store.day, self.col], np.nan)

    def grid(self, rows: np.ndarray, x: np.ndarray) -> np.ndarray:
        out = np.full(self.live.shape, np.nan)
        ok = self.col[rows] >= 0
        out[self.store.day[rows[ok]], self.col[rows[ok]]] = x[ok]
        return out


# ------------------------------------------------------------------ peers


def choose_peers(ret: np.ndarray, years: np.ndarray, candidates: dict[int, np.ndarray], count: int, days: int,
                 min_days: int) -> dict[int, np.ndarray]:
    """year -> [S, S] weights: the ``count`` candidates whose returns moved most like the stock's before the year.

    A stock with fewer than ``min_days`` returns in the window gets the mean of all candidates.
    """
    # REQ: SPEC-§1.2-02 (returns before the first day of the year only)
    out = {}
    for year, pool in candidates.items():
        first = int(np.argmax(years == year))
        c = pd.DataFrame(ret[max(0, first - days):first]).corr(min_periods=min_days).to_numpy(copy=True)
        np.fill_diagonal(c, np.nan)
        c[:, ~pool] = np.nan
        w = np.zeros(c.shape)
        for i in range(len(c)):
            at = np.flatnonzero(np.isfinite(c[i]))
            pick = at[np.argsort(-c[i, at], kind="mergesort")[:count]] if len(at) >= count else np.flatnonzero(pool & (np.arange(len(c)) != i))
            w[i, pick] = 1.0
        out[year] = w
    return out


def peer_means(x: np.ndarray, weights: dict[int, np.ndarray], years: np.ndarray) -> np.ndarray:
    """[n, S] mean of x over the peers that have a value on the day."""
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(x)
    for year, w in weights.items():
        t = years == year
        k = ok[t] @ w.T
        out[t] = np.where(k > 0, np.where(ok[t], x[t], 0) @ w.T / np.maximum(k, 1), np.nan)
    return out


# ------------------------------------------------------------------ targets


def own_target(y: np.ndarray, sd: np.ndarray, horizons, clip: float) -> np.ndarray:
    """Log return over the past volatility of the same length."""
    return np.clip(y / (sd[:, None] * np.sqrt(np.asarray(horizons, float))), -clip, clip)


# ------------------------------------------------------------------ tabular inputs


def trailing(x: np.ndarray, start: np.ndarray, windows) -> np.ndarray:
    """[N, d * windows] means of the last w days of each stock (rows of a stock are consecutive days)."""
    out = np.empty((len(x), x.shape[1] * len(windows)), np.float32)
    for a, b in zip(start[:-1], start[1:], strict=True):
        f = pd.DataFrame(x[a:b])
        out[a:b] = np.column_stack([f.rolling(w, min_periods=(w + 1) // 2).mean().to_numpy() for w in windows])
    return out


# ------------------------------------------------------------------ load


def load(cfg: dict) -> tuple[Data, object]:
    from src.tchin.hr.relative import prepare
    from src.tchin.ra import run as rr

    _, ctx, _, m, _, member, live = prepare(cfg)
    dates, inp = pd.DatetimeIndex(ctx.dates), cfg["inputs"]
    s, info = load_store(cfg["panel"], {"version": cfg["snapshot"]}, own_columns(ctx.feature_columns), dates, ctx.horizons, Path("data"))
    years, S = dates.year.to_numpy(), len(s.symbols)

    def wide(c: str) -> np.ndarray:
        a = np.full((len(dates), S), np.nan)
        a[s.day, s.stock] = s.own[c].to_numpy(float)
        return a

    ranks = np.zeros((len(dates), S), bool)
    ranks[s.day, s.stock] = np.isfinite(s.rank)
    pools = {y: ranks[years == y].any(0) for y in np.unique(years) if ranks[years == y].any()}
    ret, p = wide(RET), inp["peers"]
    w = choose_peers(ret, years, pools, p["count"], p["days"], p["min_days"])
    own = s.own.copy()
    for k in inp["peer_columns"]:
        own[f"peers__{k}"] = peer_means(wide(PEER_SOURCE[k]), w, years)[s.day, s.stock].astype(np.float32)
    sd = pd.DataFrame(ret).rolling(cfg["targets"]["own"]["vol_days"], min_periods=40).std().to_numpy()[s.day, s.stock]
    s = dataclasses.replace(s, own=own)

    series = {k: c for k, c in rr.load_config(Path("configs/ra_tchin_g22.yaml"))["series"].items() if not k.startswith("samsung")}
    names = ("own", "own_volume", "peers", *series)
    group = [2 if c.startswith("peers__") else 1 if c.startswith(VOLUME) else 0 for c in own] + list(range(3, len(names)))
    value = [not c.endswith(("__mask", "__age")) for c in own] + [True] * len(series)
    layout = GroupLayout(names, np.array(group), np.array(value), (), {i: frozenset({i}) for i in range(len(names))})
    col = pd.Index(m.symbols).get_indexer(np.array(s.symbols)[s.stock])
    return Data(s, dates, ctx.frame[list(series.values())].reset_index(drop=True), layout, m, member, live, col,
                np.maximum(sd, cfg["targets"]["own"]["vol_floor"]), forward_return(m, cfg["targets"]["relative"]["hold"])), {
                    **info, "peers_per_stock": p["count"]}


def relative_target(d: Data, clip: float, exclude: list[str]) -> np.ndarray:
    """[n, S]; the excluded stocks have no label and do not enter the mean of the day."""
    live = d.live.copy()
    live[:, [d.market.symbols.index(q) for q in exclude]] = False
    return relative(d.ret, live, clip)


__all__ = ["SAMSUNG", "Data", "choose_peers", "load", "own_target", "peer_means", "relative_target", "trailing"]
