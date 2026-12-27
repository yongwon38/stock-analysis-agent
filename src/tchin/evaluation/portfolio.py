"""Quant-style evaluation of saved forecasts: weighted single stock and top-quintile portfolios (design §8.9).

# REQ: SPEC-§8.1-05, SPEC-§8.1-09, SPEC-§8.1-11, SPEC-§8.1-12, SPEC-§8.1-13, SPEC-§7-05, PAPER-§7.2-05~08

Research evaluation, not an order path. The rules were fixed in the design document before any panel result.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.tchin.evaluation.bootstrap import hac_mean_test

START_CAPITAL = 10_000_000.0
TRADING_DAYS = 252
RISK_AVERSION, MIN_DF = 3.0, 2.5
TOP_SHARE = 0.2
COSTS = (0.0, 0.0005, 0.0015)  # per side
LIMIT = 0.31
EULER = 0.5772156649015329


@dataclass
class Market:
    """Day x stock arrays. ``gap`` = previous close -> open, ``day`` = open -> close, ``ok`` = can trade at the open."""

    dates: pd.DatetimeIndex
    symbols: list[str]
    gap: np.ndarray
    day: np.ndarray
    ok: np.ndarray
    last: np.ndarray    # [S] row of the last price
    close: np.ndarray   # forward-filled

    def window(self, a: int, b: int) -> Market:
        return Market(self.dates[a:b], self.symbols, self.gap[a:b], self.day[a:b], self.ok[a:b], self.last - a,
                      self.close[a:b])


def make_market(open_: pd.DataFrame, close: pd.DataFrame, flat: pd.DataFrame | None = None) -> Market:
    """NaN = no trade. ``flat`` marks days whose whole return is set to 0 (known price errors)."""
    c = close.to_numpy(float)
    last = np.array([np.flatnonzero(np.isfinite(c[:, j])).max(initial=-1) for j in range(c.shape[1])])
    filled = close.ffill().to_numpy(float)
    prev = np.vstack([np.full((1, c.shape[1]), np.nan), filled[:-1]])
    o = open_.to_numpy(float)
    ok = np.isfinite(o) & np.isfinite(c)
    total = np.where(ok & np.isfinite(prev), filled / prev - 1, 0.0)
    first = ok & ~np.isfinite(prev)
    gap = np.where(ok & np.isfinite(prev), o / prev - 1, 0.0)
    bad_open = (np.abs(gap) > LIMIT) & (np.abs(total) <= LIMIT)
    gap = np.where(bad_open, 0.0, gap)
    day = np.where(first, c / o - 1, (1 + total) / (1 + gap) - 1)
    # A close without an open (no auction) still moves the value, without a trade.
    late = np.isfinite(c) & ~np.isfinite(o) & np.isfinite(prev)
    day = np.where(late, filled / prev - 1, day)
    if flat is not None:
        f = flat.to_numpy(bool)
        gap, day = np.where(f, 0.0, gap), np.where(f, 0.0, day)
    return Market(pd.DatetimeIndex(close.index), list(close.columns), gap, day, ok, last, filled)


def simulate(m: Market, target: np.ndarray, h: int, cost: float = 0.0) -> dict:
    """``target[t]`` = weights decided after the close of t (all-NaN row = no signal, keep the position).

    Same timing as ``backtest.simulate``: h tranches, trades at the next open, the last row is valued at its open.
    If nothing can be traded that day the tranche waits; a single untradable stock is left as it is.
    """
    # REQ: SPEC-§1.2-02 — a position held at open t+1 depends on signals up to t only
    n, s = m.gap.shape
    pos, cash = np.zeros((h, s)), np.full(h, 1.0 / h)
    want, pending = np.zeros((h, s)), np.zeros(h, bool)
    equity, exposure, traded = np.zeros(n), np.zeros(n), 0.0
    has = np.isfinite(target).all(axis=1)
    for t in range(n):
        gone = t > m.last
        if gone.any() and pos[:, gone].any():
            cash += pos[:, gone].sum(axis=1)
            pos[:, gone] = 0.0
        pos *= 1 + m.gap[t]
        if t > 0 and has[t - 1]:
            due = np.arange(h) if t == 1 else [(t - 1) % h]
            want[due], pending[due] = target[t - 1], True
        ok = m.ok[t]
        if t == n - 1:
            out = pos.sum()
            traded += out
            equity[t] = cash.sum() + out * (1 - cost)
            exposure[t] = out / equity[t]
            break
        if pending.any() and ok.any():
            for k in np.flatnonzero(pending):
                value = cash[k] + pos[k].sum()
                locked = pos[k][~ok].sum()
                aim = np.where(ok, want[k], 0.0)
                scale = min(1.0, (1 - locked / value) / aim.sum()) if aim.sum() > 0 else 0.0
                move = np.abs(aim * scale * value - pos[k])[ok].sum()
                new = np.where(ok, aim * scale * (value - cost * move), pos[k])
                move = np.abs(new - pos[k]).sum()
                cash[k] = value - cost * move - new.sum()
                pos[k] = new
                traded += move / (equity[t - 1] or 1.0)
            pending[:] = False
        pos *= 1 + m.day[t]
        equity[t] = cash.sum() + pos.sum()
        exposure[t] = pos.sum() / equity[t]
    return {"equity": equity, "exposure": exposure, "turnover": traded}


def mean_variance_weight(loc, scale, df) -> np.ndarray:
    """clip(expected simple return / (3 x forecast variance), 0, 1); NaN forecast -> NaN."""
    nu = np.maximum(np.asarray(df, float), MIN_DF)
    var = np.asarray(scale, float) ** 2 * nu / (nu - 2)
    return np.clip((np.asarray(loc, float) + var / 2) / (RISK_AVERSION * var), 0.0, 1.0)


def top_weights(score: pd.DataFrame, m: Market, everyone: bool = False) -> np.ndarray:
    """Equal weights on the top 20% of the stocks scored and traded on the day (``everyone``: on all of them)."""
    v = score.reindex(index=m.dates, columns=m.symbols).to_numpy(float)
    v = np.where(m.ok, v, np.nan)
    out = np.full(v.shape, np.nan)
    for t in range(len(v)):
        at = np.flatnonzero(np.isfinite(v[t]))
        if len(at):
            k = len(at) if everyone else max(1, round(TOP_SHARE * len(at)))
            pick = at[np.argsort(-v[t, at], kind="mergesort")[:k]]
            out[t] = 0.0
            out[t, pick] = 1.0 / k
    return out


def momentum(m: Market) -> pd.DataFrame:
    """12-1 month momentum: close 21 days ago over close 252 days ago."""
    c = pd.DataFrame(m.close, index=m.dates, columns=m.symbols)
    return c.shift(21) / c.shift(252) - 1


def daily_returns(equity: np.ndarray) -> np.ndarray:
    return equity[1:] / equity[:-1] - 1


def sharpe_probability(r: np.ndarray, sr0: float) -> float:
    """Probabilistic Sharpe ratio: P(true per-day Sharpe > sr0), allowing for skew and fat tails."""
    sr = r.mean() / r.std(ddof=1)
    g, k = stats.skew(r), stats.kurtosis(r, fisher=False)
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(len(r) - 1) / np.sqrt(1 - g * sr + (k - 1) / 4 * sr**2)))


def expected_max_sharpe(sharpes: np.ndarray) -> float:
    """Best per-day Sharpe that len(sharpes) strategies without skill would show by luck (Bailey, López de Prado)."""
    n = len(sharpes)
    if n < 2:
        return 0.0
    return float(np.std(sharpes, ddof=1) * ((1 - EULER) * stats.norm.ppf(1 - 1 / n)
                                            + EULER * stats.norm.ppf(1 - 1 / (n * np.e))))


def summarize(sim: dict, bench: np.ndarray, h: int) -> dict:
    eq = sim["equity"]
    r, rb = daily_returns(eq), daily_returns(bench)
    years = len(r) / TRADING_DAYS
    vol = r.std(ddof=1) * TRADING_DAYS**0.5
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    cagr = float((eq[-1] / eq[0]) ** (1 / years) - 1)
    beta = float(np.cov(r, rb)[0, 1] / rb.var(ddof=1))
    resid = r - beta * rb
    active = resid.std() > 1e-9
    test = hac_mean_test(resid, lag=max(5, int(h))) if active else None
    return {"final_krw": float(START_CAPITAL * eq[-1] / eq[0]), "total_return": float(eq[-1] / eq[0] - 1), "cagr": cagr,
            "vol": float(vol), "sharpe": float(r.mean() * TRADING_DAYS / vol) if vol > 0 else float("nan"),
            "max_drawdown": mdd, "calmar": cagr / -mdd if mdd < 0 else float("nan"), "beta": beta,
            "alpha": float(resid.mean() * TRADING_DAYS), "alpha_t": float(test["t_stat"]) if active else float("nan"),
            "exposure": float(sim["exposure"][1:].mean()), "turnover_per_year": float(sim["turnover"] / years),
            "_resid": resid if active else None}


def add_luck_and_verdict(rows: list[dict]) -> None:
    """Deflated Sharpe of the residual returns over the distinct strategies of one table, then the verdict."""
    seen: dict[bytes, float] = {}
    for r in rows:
        if r["_resid"] is not None:
            seen[np.round(r["_resid"], 10).tobytes()] = r["_resid"].mean() / r["_resid"].std(ddof=1)
    sr0 = expected_max_sharpe(np.array(list(seen.values())))
    for r in rows:
        x = r.pop("_resid")
        r["n_trials"] = len(seen)
        r["luck_adjusted"] = float("nan") if x is None else sharpe_probability(x, sr0)
        r["verdict"] = ("same" if x is None else "worse" if r["alpha"] <= 0
                        else "reliable" if r["alpha_t"] >= 3 and r["luck_adjusted"] >= 0.95 else "uncertain")


def rank_ic(score: pd.DataFrame, y: pd.DataFrame, h: int, min_stocks: int = 5) -> dict:
    """Daily Spearman correlation of forecast and outcome, and the top-minus-bottom 20% outcome (log return)."""
    ic, spread = [], []
    for (_, a), (_, b) in zip(score.iterrows(), y.iterrows(), strict=True):
        ok = np.isfinite(a.to_numpy(float)) & np.isfinite(b.to_numpy(float))
        f, o = a.to_numpy(float)[ok], b.to_numpy(float)[ok]
        if ok.sum() < min_stocks or f.std() == 0 or o.std() == 0:
            continue
        ic.append(np.corrcoef(stats.rankdata(f), stats.rankdata(o))[0, 1])
        k, order = max(1, round(TOP_SHARE * len(f))), np.argsort(f, kind="mergesort")
        spread.append(o[order[-k:]].mean() - o[order[:k]].mean())
    x = np.array(ic)
    if len(x) < 2:
        return {}
    return {"rank_ic": float(x.mean()), "icir": float(x.mean() / x.std(ddof=1)),
            "rank_ic_t": float(hac_mean_test(x, h=h)["t_stat"]), "quintile_spread": float(np.mean(spread)),
            "ic_days": len(x)}


def load_panel_market(raw: Path, moves: Path, symbols: list[str], dates: pd.DatetimeIndex) -> Market:
    from src.tchin.data.panel_dataset import NAVER_PRICE_CAP

    o, c = {}, {}
    for s in symbols:
        f = pd.read_parquet(raw / "prices" / f"{s}.parquet").set_index("trade_date")
        f.index = pd.DatetimeIndex(f.index)
        good = (f["close"] > 0) & (f["volume"] > 0)
        if f["source"].iloc[0] == "naver":
            good &= f["close"] != NAVER_PRICE_CAP
        c[s] = f["close"].where(good).reindex(dates)
        o[s] = f["open"].where(good & (f["open"] > 0)).reindex(dates)
    close, open_ = pd.DataFrame(c)[symbols], pd.DataFrame(o)[symbols]
    mv = pd.read_parquet(moves)
    mv = mv[mv["symbol"].isin(symbols) & ((mv["kind"] == "error") | (mv["kind"].isin(["halt", "final_trading"]) & (mv["move"] > 0)))]
    flat = pd.DataFrame(False, index=dates, columns=symbols)
    for s, d in zip(mv["symbol"], pd.DatetimeIndex(mv["trade_date"]), strict=True):
        if d in flat.index:
            flat.loc[d, s] = True
    return make_market(open_, close, flat)


def positions(mu: np.ndarray, band: float, held: bool = False) -> np.ndarray:
    """0/1 after each close: 1 above +band, 0 below -band, otherwise as before. NaN forecast keeps the position."""
    out, now = np.empty(len(mu)), float(held)
    for t, x in enumerate(mu):
        now = 1.0 if x > band else 0.0 if x < -band else now
        out[t] = now
    return out


def events(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Days after whose close the position is changed: buys, sells."""
    step = np.diff(pos, prepend=0.0)
    return np.flatnonzero(step > 0), np.flatnonzero(step < 0)


def trades(pos: np.ndarray, fill: np.ndarray, cost: float) -> tuple[np.ndarray, np.ndarray]:
    """Net return of each closed purchase, and what each sale saved until the next purchase (both after two costs).

    ``fill[t]`` is the open at which a decision made after the close of t is filled. An unfinished last leg is left out.
    """
    b, s = events(pos)
    net = (1 - cost) ** 2
    k = min(len(b), len(s))
    j = min(len(s), len(b) - 1)
    return fill[s[:k]] / fill[b[:k]] * net - 1, fill[s[:max(j, 0)]] / fill[b[1:j + 1]] * net - 1
