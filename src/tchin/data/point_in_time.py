"""Point-in-time alignment of the wide market table under a per-column availability contract.

# REQ: SPEC-§1.2-01, SPEC-§1.2-02, SPEC-§1.2-03, SPEC-§8.1-05, PAPER-§2.2-01, PAPER-§2.2-02
Timing basis: the cutoff tau_t is KRX trading day t at 18:00 KST (after the regular close and after-hours trading).
The US session of US date t-1 closes at 06:00 KST on day t (before tau_t); the US session of US
date t has not closed by tau_t. Raw dates (``trade_date``) are source-market dates; they are never
joined by equal date (SPEC-§1.2-03). Each column carries an :class:`AvailabilityRule` that fixes,
for each row t, the latest source date ``d`` allowed into the row; the latest non-null value with
date <= that bound is taken (``pd.merge_asof``, backward).

Rules (row t, previous KRX trading day p):
  KR_SAME_DAY      d <= t                        (Korean market data, final after the close)
  US_PREV_SESSION  d <  t  (strictly)            (US stocks/indexes/VIX/rates/fear-greed)
  GLOBAL_LAG1      d <= p                        (FX, commodities, DXY: close times differ)
  KR_NIGHT_PREV    d <= p                        (KOSPI200 night futures: session ends next morning)
  UST_LAG2         d <= t - 2 calendar days      (Treasury daily par yield table)
For the first row p does not exist and the bound is t - 1 calendar day (still strictly earlier).

Cutoff definition: tau_t = KRX trading day t at 18:00 Asia/Seoul (daily volume includes after-hours
trading up to 18:00; design §5). ``available_at`` of an observation is tau of the first KRX trading day
whose rule admits it (NaT if no calendar day admits it); see :func:`observation_records`.

Output per column ``c``: ``c`` (value or NaN), ``c__mask``, ``c__age`` and ``c__obs_date`` (the source
date actually used, NaT when masked).

``__age`` definition: let q be the rule's query bound for row t (t for KR_SAME_DAY, t - 1 calendar day
for US_PREV_SESSION, the previous KRX day for GLOBAL_LAG1 and KR_NIGHT_PREV, t - 2 calendar days for
UST_LAG2). age = the number of KRX trading days k with obs_date < k <= q. The freshest value the rule
allows therefore has age 0 under every rule; a US holiday (no new US session) or a stalled series adds
one per KRX trading day, so US_PREV_SESSION across a US holiday has age >= 1. ``age`` is NaN when no
observation is available.

``__mask`` is 0 when the value is a valid, in-range observation and 1 when it is missing: no
observation at or before the bound (late-start series), or ``age > max_age`` (the value is then set
to NaN). Values are never forward-filled beyond max_age (SPEC-§1.2-05; PAPER-§2.2-03 mask + stale age).
Repeated carried values must not be read as zero returns (SPEC-§1.2-04): use mask/age downstream.

``max_age`` precedence: the contract file may carry per-column max ages (``load_max_ages``); pass
them as ``max_ages``. The ``max_age`` argument is the default for columns without an override.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tchin.data.calendar import krx_trading_days

DEFAULT_CONTRACT_PATH = "configs/data_contract.yaml"


class AvailabilityRule(str, Enum):
    KR_SAME_DAY = "KR_SAME_DAY"
    US_PREV_SESSION = "US_PREV_SESSION"
    GLOBAL_LAG1 = "GLOBAL_LAG1"
    KR_NIGHT_PREV = "KR_NIGHT_PREV"
    UST_LAG2 = "UST_LAG2"


def _read_contract_file(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def load_contract(path: str | Path = DEFAULT_CONTRACT_PATH) -> dict[str, AvailabilityRule]:
    """Read ``columns: {name: RULE}`` from the data contract file."""
    raw = _read_contract_file(path).get("columns", {})
    return {col: AvailabilityRule(rule) for col, rule in raw.items()}


def load_max_ages(path: str | Path = DEFAULT_CONTRACT_PATH) -> dict[str, int]:
    """Read optional per-column ``max_age: {name: KRX trading days}`` overrides."""
    raw = _read_contract_file(path).get("max_age", {}) or {}
    return {col: int(age) for col, age in raw.items()}


def _query_dates(rule: AvailabilityRule, days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Latest source date allowed into each row t (inclusive bound)."""
    one_day = pd.Timedelta(days=1)
    if rule is AvailabilityRule.KR_SAME_DAY:
        return days
    if rule is AvailabilityRule.US_PREV_SESSION:
        return days - one_day  # d < t strictly (dates are day-granular)
    if rule in (AvailabilityRule.GLOBAL_LAG1, AvailabilityRule.KR_NIGHT_PREV):
        prev = days.to_series().shift(1)
        prev = prev.fillna(days.to_series() - one_day)  # first row: strictly earlier day
        return pd.DatetimeIndex(prev.to_numpy())
    if rule is AvailabilityRule.UST_LAG2:
        return days - pd.Timedelta(days=2)
    raise ValueError(f"unknown rule {rule}")


def align_point_in_time(
    raw: pd.DataFrame,
    contract: dict[str, AvailabilityRule],
    *,
    max_age: int,
    max_ages: dict[str, int] | None = None,
    columns: list[str] | None = None,
    days: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Align ``raw`` (indexed by source date) onto KRX trading days under ``contract``.

    ``columns`` defaults to every raw column: a column without a contract rule raises
    ``KeyError`` (so unvetted columns can never enter the features). Contract columns absent from
    ``raw`` are ignored. ``max_ages`` overrides ``max_age`` per column. ``days`` sets the KRX calendar when
    ``raw`` holds another stock (panel); by default it is derived from the Samsung close.
    """
    # REQ: SPEC-§1.2-05, PAPER-§2.2-03
    cols = list(raw.columns) if columns is None else list(columns)
    missing = [c for c in cols if c not in contract]
    if missing:
        raise KeyError(f"no availability rule in data contract for columns: {missing}")
    overrides = max_ages or {}

    days = krx_trading_days(raw) if days is None else pd.DatetimeIndex(days)
    src_index = pd.DatetimeIndex(pd.to_datetime(raw.index)).astype("datetime64[ns]")
    out: dict[str, np.ndarray | pd.Series] = {}
    for col in cols:
        rule = contract[col]
        cap = overrides.get(col, max_age)
        series = pd.Series(raw[col].to_numpy(), index=src_index).dropna().sort_index()
        right = pd.DataFrame({"obs_date": series.index, "value": series.to_numpy(dtype="float64")})
        left = pd.DataFrame({"q": _query_dates(rule, days).astype("datetime64[ns]")})
        merged = pd.merge_asof(left, right, left_on="q", right_on="obs_date", direction="backward")
        value = merged["value"].to_numpy(dtype="float64")
        has_obs = merged["obs_date"].notna().to_numpy()
        # KRX trading days k with obs_date < k <= q (q = the rule's query bound)
        obs = merged["obs_date"].to_numpy(dtype="datetime64[ns]")
        day_vals = days.to_numpy()
        n_le_d = np.searchsorted(day_vals, obs, side="right")
        n_le_q = np.searchsorted(day_vals, merged["q"].to_numpy(dtype="datetime64[ns]"), side="right")
        age = (n_le_q - n_le_d).astype("float64")
        age[~has_obs] = np.nan
        stale = has_obs & (age > cap)
        value = np.where(has_obs & ~stale, value, np.nan)
        out[col] = value
        out[f"{col}__mask"] = (~has_obs | stale).astype("int8")
        out[f"{col}__age"] = age
        out[f"{col}__obs_date"] = pd.to_datetime(
            pd.Series(np.where(has_obs & ~stale, obs, np.datetime64("NaT", "ns")))
        ).to_numpy()
    return pd.DataFrame(out, index=days)


def observation_records(
    raw: pd.DataFrame,
    contract: dict[str, AvailabilityRule],
    *,
    source_ids: dict[str, str],
    assets: dict[str, str],
    vintage: str,
) -> pd.DataFrame:
    """Long table of observations with their availability time.

    # REQ: SPEC-§1.2-01, PAPER-§2.2-03
    Columns: event_time (source date), available_at, source_id, vintage, asset, column, value; one row per
    non-null raw cell of a contracted column. ``available_at`` is tau of the first KRX trading day whose
    rule admits the observation (tau_t = t 18:00 Asia/Seoul, tz-aware); NaT when no calendar day admits it.
    Contracted columns present in ``raw`` must have entries in ``source_ids`` and ``assets`` (KeyError).
    """
    days = krx_trading_days(raw)
    src_index = pd.DatetimeIndex(pd.to_datetime(raw.index)).astype("datetime64[ns]")
    tau = (days + pd.Timedelta(hours=18)).tz_localize("Asia/Seoul")
    frames = []
    for col in (c for c in raw.columns if c in contract):
        source_id, asset = source_ids[col], assets[col]
        series = pd.Series(raw[col].to_numpy(), index=src_index).dropna().sort_index()
        q = _query_dates(contract[col], days).to_numpy(dtype="datetime64[ns]")
        # q is non-decreasing: first day with q >= d admits the observation
        first = np.searchsorted(q, series.index.to_numpy(dtype="datetime64[ns]"), side="left")
        avail = pd.DatetimeIndex(
            [tau[i] if i < len(tau) else pd.NaT for i in first], tz="Asia/Seoul"
        )
        frames.append(
            pd.DataFrame(
                {
                    "event_time": series.index,
                    "available_at": avail,
                    "source_id": source_id,
                    "vintage": vintage,
                    "asset": asset,
                    "column": col,
                    "value": series.to_numpy(dtype="float64"),
                }
            )
        )
    if not frames:
        return pd.DataFrame(
            columns=["event_time", "available_at", "source_id", "vintage", "asset", "column", "value"]
        )
    return pd.concat(frames, ignore_index=True)
