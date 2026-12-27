"""One day's forecast from the frozen model, the checks before it may be saved, and scoring.

# REQ: SPEC-§1.2-02 (inputs up to the cutoff), SPEC-§3.2-04 (median, probability, quantiles), SPEC-§9-10
"""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone

import numpy as np
import pandas as pd
from scipy import stats

from src.tchin.data.calendar import krx_trading_days
from src.tchin.evaluation.portfolio import (
    START_CAPITAL,
    events,
    make_market,
    mean_variance_weight,
    positions,
    simulate,
    trades,
)
from src.tchin.models.baselines.econometric import GARCHT
from src.tchin.serving.registry import matrix

KST = timezone(timedelta(hours=9))
CUTOFF, OPEN = time(18, 0), time(9, 0)
PREOPEN = time(8, 0)  # no Korean trade of the day exists before this (the earliest venue opens at 08:00)
FIELDS = ("open", "high", "low", "close", "volume")


class Refused(Exception):
    """The forecast must not be saved; the text says why and is stored with the run."""


def columns(symbol: str) -> list[str]:
    return [f"kr_{symbol}_{f}" for f in FIELDS]


def prices(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Trading days with open, close, ``traded`` and the daily log return between traded days."""
    d = raw.loc[krx_trading_days(raw), columns(symbol)].copy()
    d.columns = list(FIELDS)
    copied = (d.eq(d.shift(1))).all(axis=1)  # a padded copy of the previous row is not a trade
    d["traded"] = (d["volume"] > 0) & ~copied
    c = d["close"].where(d["traded"])
    prev = c.ffill().shift(1)
    d["ret"] = np.log(c / prev)
    return d


def sessions() -> pd.DatetimeIndex:
    """KRX sessions. Constitution Day (July 17) is a holiday again from 2026, which the calendar package lacks."""
    from src.tchin.data.calendar import _xkrx_sessions

    d = _xkrx_sessions()
    return d[~((d.year >= 2026) & (d.month == 7) & (d.day == 17))]


def _at(day, t: time) -> datetime:
    return datetime.combine(pd.Timestamp(day).date(), t, tzinfo=KST)


def last_closed(now: datetime, days: pd.DatetimeIndex) -> pd.Timestamp:
    """The last KRX session whose 18:00 has passed."""
    now = now.astimezone(KST)
    if days[-1] <= pd.Timestamp(now.date()):
        raise Refused("거래일 달력이 오늘까지 없어요.")
    i = int(days.searchsorted(pd.Timestamp(now.date()), side="right")) - 1
    return days[i] if _at(days[i], CUTOFF) <= now else days[i - 1]


def as_of_day(now: datetime, days: pd.DatetimeIndex) -> pd.Timestamp:
    """The last closed session; refused once the next session has opened."""
    day = last_closed(now, days)
    if _at(days[days.get_loc(day) + 1], OPEN) <= now:
        raise Refused("장이 이미 열려서 지난 거래일의 예측을 만들지 않았어요.")
    return day


def confirmed(day: pd.Timestamp, runs: pd.DataFrame) -> bool:
    """Was the close of ``day`` collected after 18:00 of that day?

    ``runs``: collections of the Korean stocks (started_at, start_date, end_date, status). If a collection also ran
    during the day (08:00 to 18:00), its intraday price may still be in the table when the evening one returned no
    row, so that day counts only after a collection on a later date.
    """
    # REQ: SPEC-§1.2-02
    cover = runs[(pd.to_datetime(runs["start_date"]) <= day) & (pd.to_datetime(runs["end_date"]) >= day)]
    at = pd.to_datetime(cover["started_at"], utc=True)
    early = ((at >= _at(day, PREOPEN)) & (at < _at(day, CUTOFF))).any()
    since = _at(day + pd.Timedelta(days=1), time(0)) if early else _at(day, CUTOFF)
    return bool(((at >= since) & (cover["status"] == "success")).any())


def settled(d: pd.DataFrame, now: datetime, days: pd.DatetimeIndex, runs: pd.DataFrame) -> pd.DataFrame:
    """Rows up to the last day with a confirmed close. Nothing later may be read, for forecasts or for scores."""
    d = d.loc[:last_closed(now, days)]
    n = len(d)
    while n and not confirmed(d.index[n - 1], runs):
        n -= 1
    return d.iloc[:n]


def _problem(d: pd.DataFrame, days: pd.DatetimeIndex, first, last, max_move: float) -> str | None:
    """Missing sessions or an impossible daily move after ``first`` up to ``last``."""
    span = days[(days > first) & (days <= last)]
    gap = span.difference(d.index)
    if len(gap):
        return f"{gap[0].date()} 자료가 비어 있어요."
    move = np.expm1(d.loc[span, "ret"]).abs()
    if (move > max_move + 0.005).any():
        return f"{move.idxmax().date()}의 가격 변화가 제한폭보다 커서 자료를 확인해야 해요."
    return None


def check(d: pd.DataFrame, day: pd.Timestamp, days: pd.DatetimeIndex, fitted_until: str, max_move: float) -> None:
    """``d`` is settled. Every day since the fit is checked: a split can break the prices at an older date."""
    if day not in d.index:
        raise Refused(f"{day.date()}의 확정된 종가가 아직 없어요.")
    row = d.loc[day]
    if np.isnan(row["volume"]):
        raise Refused(f"{day.date()}의 거래량이 아직 없어요.")
    if not row["traded"]:
        raise Refused(f"{day.date()}에 거래가 없었어요.")
    if why := _problem(d, days, pd.Timestamp(fitted_until), day, max_move):
        raise Refused(why)


def row(h: int, base: float, loc: float, scale: float, df: float, cfg: dict) -> dict:
    """The stored numbers of one horizon from its Student-t distribution."""
    if not np.isfinite([loc, scale, df]).all():
        raise Refused("모델이 숫자를 만들지 못했어요.")
    up = float(stats.t.sf(-loc / scale, df))
    low, high = (base * float(np.exp(loc + scale * stats.t.ppf(q, df))) for q in cfg["range"])
    o = cfg["opinion"]
    return {"horizon": h, "base_price": base, "loc": loc, "scale": scale, "df": df, "prob_up": up,
            "price_median": base * float(np.exp(loc)), "price_low": low, "price_high": high,
            "opinion": "up" if up >= o["up_at_least"] else "down" if up <= o["down_at_most"] else "neutral"}


def forecast(model: dict, d: pd.DataFrame, day: pd.Timestamp, cfg: dict) -> list[dict]:
    """One row per horizon. Only rows up to ``day`` are read."""
    ret = d.loc[model["first_day"]:day, "ret"]
    if str(ret.index[0].date()) != model["first_day"]:
        raise Refused("모델이 배운 첫날의 자료가 없어요.")
    X, base, out = matrix(ret, model["ret_mean"], model["ret_std"]), float(d.loc[day, "close"]), []
    for h, spec in ((int(k), v) for k, v in model["horizons"].items()):
        m = GARCHT(spec["p"], spec["q"], horizon=h)
        m.start_pos_, m.h_, m.mu_, m.sd_ = 0, h, model["ret_mean"], model["ret_std"]
        m.params_ = pd.Series(spec["params"])
        dist = m.predict(X)
        loc, scale, df = (float(np.asarray(v)[-1]) for v in (dist.loc, dist.scale, dist.df))
        out.append(row(h, base, loc, scale, df, cfg))
    return out


def score(pending: pd.DataFrame, d: pd.DataFrame, days: pd.DatetimeIndex, max_move: float) -> tuple[list[dict], list[str]]:
    """Outcomes of forecasts whose target session is settled in ``d``, and why others cannot be scored.

    Outcomes are never changed later, so a doubtful one waits. The target is counted on the exchange calendar.
    """
    out, problems = [], []
    for f in pending.itertuples():
        day = pd.Timestamp(f.as_of_date)
        target = days[days.get_loc(day) + int(f.horizon)]
        if d.empty or target > d.index[-1]:
            continue
        why = None
        if day not in d.index:
            why = "기준일 자료가 없어요."
        elif abs(d.loc[day, "close"] / f.base_price - 1) > 1e-6:
            why = "저장한 기준가와 지금 자료가 달라요."
        else:
            why = _problem(d, days, day, target, max_move)
            if why is None and np.isnan(d.loc[target, "volume"]):
                why = f"{target.date()}의 거래량이 아직 없어요."
        if why:
            problems.append(f"{day.date()} 예측: {why}")
            continue
        end = d.loc[target]
        r = float(np.log(end["close"] / d.loc[day, "close"])) if end["traded"] else None  # no trade: no true price
        out.append({"forecast_id": f.id, "target_date": target.date(), "realized_return": r})
    return out, problems


def summarize(done: pd.DataFrame, model: dict, d: pd.DataFrame, first: pd.DataFrame, cfg: dict) -> dict:
    """The numbers of the record page. ``done``: scored forecasts; ``first``: all 1-day forecasts."""
    # REQ: SPEC-§8.1-09, PAPER-§7.2-05 (per horizon), SPEC-§8.1-12 (money apart from accuracy)
    out = {}
    done = done.dropna(subset=["realized_return"])
    for h in cfg["horizons"]:
        g = done[done["horizon"] == h]
        y = g["realized_return"].to_numpy(float)
        up, down = (g["opinion"] == "up").to_numpy(), (g["opinion"] == "down").to_numpy()
        r = {"n": len(g), "up_calls": int(up.sum()), "up_hits": int((up & (y > 0)).sum()),
             "down_calls": int(down.sum()), "down_hits": int((down & (y < 0)).sum()),
             "actual_up": int((y > 0).sum()), "actual_down": int((y < 0).sum())}
        end = np.exp(y) * g["base_price"].to_numpy(float)
        r["in_range"] = int(((end >= g["price_low"]) & (end <= g["price_high"])).sum())
        if len(g) >= cfg["min_scored"]:
            base = ((y - model["horizons"][str(h)]["hist_mean"]) ** 2).sum()
            r["r2"] = 1 - float(((y - g["loc"].to_numpy(float)) ** 2).sum() / base)
        out[str(h)] = r
    out = {"horizons": out, "min_scored": cfg["min_scored"], "money": money(first, d, cfg.get("band"))}
    if cfg.get("band"):
        out["position"] = position(first, d, cfg["band"])
        out["signals"] = signals(done[done["horizon"] == 1], cfg["band"])
        out["round_trips"] = round_trips(first, d, cfg["band"])
    return out


def _by_day(first: pd.DataFrame) -> pd.DataFrame:
    return first.assign(day=pd.to_datetime(first["as_of_date"])).set_index("day").sort_index()


def position(first: pd.DataFrame, d: pd.DataFrame, band: float) -> dict | None:
    """The virtual position decided after the last close; a day without a forecast keeps it. No order is sent."""
    if first.empty:
        return None
    loc = _by_day(first)["loc"]
    loc = loc.reindex(d.loc[loc.index[0]:].index.union(loc.index))
    p = positions(loc.to_numpy(float), band)
    moved = np.flatnonzero(np.diff(p, prepend=0.0))
    return {"held": bool(p[-1]), "as_of": str(loc.index[-1].date()), "band": band, "trades": len(moved),
            "last_change": str(loc.index[moved[-1]].date()) if len(moved) else None, "log": _log(loc, p)}


def _log(loc: pd.Series, p: np.ndarray, last: int = 60) -> list[dict]:
    """What the rule said after each close, newest first: buy, sell, keep (in stock) or wait (in cash)."""
    before = np.concatenate([[0.0], p[:-1]])
    word = {(0, 1): "buy", (1, 0): "sell", (1, 1): "keep", (0, 0): "wait"}
    rows = [{"day": str(t.date()), "forecast": None if np.isnan(x) else float(np.expm1(x)), "action": word[int(a), int(b)]}
            for t, x, a, b in zip(loc.index, loc, before, p, strict=True)]
    return rows[::-1][:last]


def signals(g: pd.DataFrame, band: float) -> dict:
    """How often the next close went the way of a forecast beyond the band; ``g``: scored 1-day forecasts."""
    y, up, down = g["realized_return"], g["loc"] > band, g["loc"] < -band
    return {"n": len(g), "up": int(up.sum()), "up_hits": int((up & (y > 0)).sum()), "down": int(down.sum()),
            "down_hits": int((down & (y < 0)).sum()), "actual_up": int((y > 0).sum()), "actual_down": int((y < 0).sum())}


def round_trips(first: pd.DataFrame, d: pd.DataFrame, band: float, cost: float = 0.0015, last: int = 20) -> dict | None:
    """Precision on the days the rule traded: purchases sold at a gain, sales bought back cheaper, both after cost.

    The same count as docs/research/s0/trade_precision_results.md. A trade whose other side is not filled yet is not counted.
    """
    # REQ: SPEC-§8.1-11 (fills and cost), SPEC-§8.1-12
    if first.empty:
        return None
    f = _by_day(first)
    w = d.loc[f.index[0]:]
    pos = positions(f["loc"].reindex(w.index).to_numpy(float), band)
    fill = w["open"].where(w["traded"]).bfill().shift(-1).to_numpy(float)  # decided after the close, filled at the next traded open
    gain, saved = trades(pos, fill, cost)
    b, s = events(pos)
    day = [str(t.date()) for t in w.index]
    rows = [{"kind": "buy", "day": day[b[i]], "until": day[s[i]], "result": float(x)} for i, x in enumerate(gain) if np.isfinite(x)]
    rows += [{"kind": "sell", "day": day[s[i]], "until": day[b[i + 1]], "result": float(x)} for i, x in enumerate(saved) if np.isfinite(x)]
    won = lambda k: sum(r["kind"] == k and r["result"] > 0 for r in rows)
    return {"cost": cost, "buys": sum(r["kind"] == "buy" for r in rows), "buy_wins": won("buy"),
            "sells": sum(r["kind"] == "sell" for r in rows), "sell_wins": won("sell"),
            "log": sorted(rows, key=lambda r: (r["until"], r["day"]), reverse=True)[:last]}


def money(first: pd.DataFrame, d: pd.DataFrame, band: float | None = None) -> dict | None:
    """The live 1-day forecasts traded by the performance page's weights, or 0/1 beyond ``band``, against holding."""
    if first.empty:
        return None
    f = _by_day(first)
    w = d.loc[f.index[0]:]
    if len(w) < 3:  # decide, buy at the next open, value at a later open
        return None
    ok = w["traded"]
    m = make_market(w[["open"]].where(ok, axis=0), w[["close"]].where(ok, axis=0))
    if band is None:
        weight = pd.Series(mean_variance_weight(f["loc"], f["scale"], f["df"]), index=f.index).reindex(w.index)
    else:
        weight = pd.Series(positions(f["loc"].reindex(w.index).to_numpy(float), band), index=w.index)
    run = lambda t, c: float(simulate(m, t, 1, c)["equity"][-1] * START_CAPITAL)
    target, hold = weight.to_numpy(float)[:, None], np.ones((len(w), 1))
    return {"start": START_CAPITAL, "from": str(w.index[0].date()), "to": str(w.index[-1].date()),
            "model": run(target, 0.0), "hold": run(hold, 0.0),
            "model_cost": run(target, 0.0015), "hold_cost": run(hold, 0.0015)}
