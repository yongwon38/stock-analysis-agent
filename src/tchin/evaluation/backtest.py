"""Research profit simulation of saved forecasts (design §8.8). Not an order path.

# REQ: SPEC-§8.1-11, SPEC-§8.1-12, SPEC-§8.1-13, PAPER-§7.2-06. Costs are zero by user instruction
# (2026-12-23, DEVIATIONS.md SPEC-§8.1-11); ``cost_per_side`` restores a proportional cost.

Rules, fixed before any profit figure was computed:
- forecast loc > 0 -> hold Samsung, else cash (0% interest); no short, no leverage;
- a signal of day t trades at the next valid open after t (the forecast exists only after the close of t);
- horizon h: h equal tranches; tranche k decides on signal days k, k+h, k+2h, ...; all start on the first signal;
- a decision equal to the current position trades nothing; a day without a forecast keeps the position;
- every model and horizon uses the same window, so buy-and-hold is one number per run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.evaluation.bootstrap import block_bootstrap_ci

START_CAPITAL = 10_000_000.0
TRADING_DAYS = 252


def simulate(opens: np.ndarray, closes: np.ndarray, signal: np.ndarray, h: int,
             cost_per_side: float = 0.0) -> dict:
    """``signal[t]`` is 1 (hold), 0 (cash) or NaN (no forecast), known after the close of t.

    Trades execute at ``opens[t+1]``, or the next finite open. The last row only marks the end: positions are
    valued at its open. Returns daily equity (value at each close; last row at the open) and round trips.
    """
    # REQ: SPEC-§1.2-02 — a position held at open t+1 depends on signals up to t only
    n = len(opens)
    equity = np.zeros(n)
    exposure = np.zeros(n)
    trips: list[float] = []
    n_trades = 0
    for k in range(h):
        cash, shares, entry = 1.0 / h, 0.0, 0.0
        want = 0.0
        for t in range(n):
            if t > 0:
                s = signal[t - 1]
                if (t - 1 == 0 or (t - 1) % h == k) and np.isfinite(s):
                    want = float(s)
                if np.isfinite(opens[t]) and t < n - 1:
                    if want > 0 and shares == 0:
                        shares, entry = cash * (1 - cost_per_side) / opens[t], cash
                        cash, n_trades = 0.0, n_trades + 1
                    elif want == 0 and shares > 0:
                        cash, shares = shares * opens[t] * (1 - cost_per_side), 0.0
                        trips.append(cash / entry - 1)
                        n_trades += 1
            if t == n - 1 and shares > 0:
                cash, shares = shares * opens[t] * (1 - cost_per_side), 0.0
                trips.append(cash / entry - 1)
                n_trades += 1
                exposure[t] += 1.0 / h
            elif shares > 0:
                exposure[t] += 1.0 / h
            equity[t] += cash + shares * closes[t]
    return {"equity": equity, "exposure": exposure, "trips": np.asarray(trips), "n_trades": n_trades}


def _summary(sim: dict, bench: np.ndarray, h: int) -> dict:
    eq = sim["equity"]
    r, rb = np.diff(np.log(eq)), np.diff(np.log(bench))
    years = (len(eq) - 1) / TRADING_DAYS
    lo, hi = block_bootstrap_ci(r - rb, block_len=max(5, int(h)), n_boot=2000, seed=0)
    trips = sim["trips"]
    win, loss = trips[trips > 0], trips[trips <= 0]
    mean = lambda x: float(x.mean()) if x.size else float("nan")  # noqa: E731
    return {
        "final_krw": float(START_CAPITAL * eq[-1] / eq[0]),
        "profit_krw": float(START_CAPITAL * (eq[-1] / eq[0] - 1)),
        "cagr": float((eq[-1] / eq[0]) ** (1 / years) - 1),
        "excess_log_return_per_year": float((r - rb).mean() * TRADING_DAYS),
        "excess_ci_lo": float(lo * TRADING_DAYS), "excess_ci_hi": float(hi * TRADING_DAYS),
        "max_drawdown": float((eq / np.maximum.accumulate(eq) - 1).min()),
        "exposure": float(sim["exposure"][1:].mean()), "n_trades": int(sim["n_trades"]),
        "n_round_trips": int(trips.size), "win_rate": float((trips > 0).mean()) if trips.size else float("nan"),
        "avg_win": mean(win), "avg_loss": mean(loss),
    }


def load_prices(snapshot_dir: Path, p_start: str) -> pd.DataFrame:
    """Samsung open/close by trade date, strictly before P. Non-trading rows have a NaN open."""
    # REQ: SPEC-§8.1-04
    base = pd.read_parquet(snapshot_dir / "dataset.parquet", columns=["trade_date", "origin_traded"])
    obs = pd.read_parquet(snapshot_dir / "observations.parquet", columns=["event_time", "column", "value"])
    obs = obs[obs["column"].isin(["kr_005930_open", "kr_005930_close"])]
    wide = obs.assign(event_time=pd.to_datetime(obs["event_time"])).pivot(index="event_time", columns="column",
                                                                          values="value")
    dates = pd.DatetimeIndex(base["trade_date"])
    px = wide.reindex(dates).rename(columns=lambda c: c.rsplit("_", 1)[1])
    px["open"] = px["open"].where((px["open"] > 0) & base["origin_traded"].to_numpy())
    px["close"] = px["close"].where(px["close"] > 0).ffill()
    return px[px.index < pd.Timestamp(p_start)]


def evaluate(pred: pd.DataFrame, px: pd.DataFrame, cost_per_side: float = 0.0,
             curves: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Profit table for every model x horizon on one common window, plus buy-and-hold.

    ``curves``, if given, is filled with (model, horizon) -> equity Series in KRW."""
    span = pred.groupby(["model", "horizon"])["date"].agg(["min", "max"])
    start, last_signal = span["min"].max(), span["max"].min()  # common to all models and horizons
    w = px.loc[start:]
    end = w.index.searchsorted(last_signal, side="right")
    while end < len(w) and not np.isfinite(w["open"].iloc[end]):
        end += 1
    if end >= len(w):
        raise ValueError("no open after the last signal inside the allowed period")
    return run_window(pred, w.iloc[: end + 1], cost_per_side, curves)


def evaluate_year(pred: pd.DataFrame, px: pd.DataFrame, year: int, curves: dict | None = None,
                  min_share: float = 0.9) -> tuple[pd.DataFrame, dict]:
    """The same rules restarted with the start capital on the first trading day of ``year``.

    A horizon is left out when forecasts exist for less than ``min_share`` of the year's days (saved forecasts
    stop h days before P, so the last year has no complete 60- and 120-day results).
    """
    w = px[px.index.year == year]
    while len(w) and not np.isfinite(w["open"].iloc[-1]):
        w = w.iloc[:-1]
    pred = pred[pred["date"].isin(w.index)]
    days = pred.groupby("horizon")["date"].nunique()
    return run_window(pred[pred["horizon"].isin(days.index[days >= min_share * len(w)])], w, 0.0, curves)


def run_window(pred: pd.DataFrame, w: pd.DataFrame, cost_per_side: float,
               curves: dict | None) -> tuple[pd.DataFrame, dict]:
    o, c = w["open"].to_numpy(float), w["close"].to_numpy(float)
    bh = simulate(o, c, np.ones(len(w)), 1, cost_per_side)
    rows = [{"model": "buy_and_hold", "horizon": 0, **_summary(bh, bh["equity"], 1)}]
    keep = curves if curves is not None else {}
    keep[("buy_and_hold", 0)] = pd.Series(START_CAPITAL * bh["equity"], index=w.index)
    for (m, h), g in pred.groupby(["model", "horizon"]):
        loc = g.set_index("date")["loc"].reindex(w.index).to_numpy(float)
        sig = np.where(np.isfinite(loc), (loc > 0).astype(float), np.nan)
        sim = simulate(o, c, sig, int(h), cost_per_side)
        keep[(m, int(h))] = pd.Series(START_CAPITAL * sim["equity"], index=w.index)
        rows.append({"model": m, "horizon": int(h), **_summary(sim, bh["equity"], int(h))})
    info = {"start": str(w.index[0].date()), "end": str(w.index[-1].date()), "days": len(w),
            "start_capital_krw": START_CAPITAL, "cost_per_side": cost_per_side}
    return pd.DataFrame(rows), info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Profit simulation of saved forecasts (pre-P only)")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    a = ap.parse_args(argv)
    man = json.loads((a.run_dir / "manifest.json").read_text(encoding="utf-8"))
    pred = pd.read_parquet(a.run_dir / "predictions.parquet")
    px = load_prices(a.data_root / "clean" / man["snapshot_version"], man["p_start"])
    table, info = evaluate(pred, px)
    table.to_csv(a.run_dir / "profit_metrics.csv", index=False)
    (a.run_dir / "profit_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info))
    print(table.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
