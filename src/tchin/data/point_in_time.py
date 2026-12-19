"""Point-in-time alignment of the wide market table under a per-column availability contract.

# REQ: SPEC-§1.2-01, SPEC-§1.2-02, SPEC-§1.2-03, SPEC-§8.1-05, PAPER-§2.2-01, PAPER-§2.2-02
Timing basis: the cutoff tau_t is just after the KRX close (15:30 KST) of KRX trading day t.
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

Output per column ``c``: ``c`` (value or NaN), ``c__mask`` and ``c__age``.

``__age`` definition: the number of KRX trading days between the observation actually used
(source date d) and row t, counted under the column's rule, i.e. the number of KRX trading days k
with d < k <= t, minus the rule's nominal lag (0 for KR_SAME_DAY, 1 for every other rule), floored
at 0. A freshly available observation therefore has age 0; a US holiday (no new US session) or a
stalled series raises it by one per KRX trading day. ``age`` is NaN when no observation is available.
Consequences: US_PREV_SESSION across a US holiday has age >= 1.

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


_NOMINAL_LAG = {
    AvailabilityRule.KR_SAME_DAY: 0,
    AvailabilityRule.US_PREV_SESSION: 1,
    AvailabilityRule.GLOBAL_LAG1: 1,
    AvailabilityRule.KR_NIGHT_PREV: 1,
    AvailabilityRule.UST_LAG2: 1,
}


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
) -> pd.DataFrame:
    """Align ``raw`` (indexed by source date) onto KRX trading days under ``contract``.

    ``columns`` defaults to every raw column: a column without a contract rule raises
    ``KeyError`` (so unvetted columns can never enter the features). Contract columns absent from
    ``raw`` are ignored. ``max_ages`` overrides ``max_age`` per column.
    """
    # REQ: SPEC-§1.2-05, PAPER-§2.2-03
    cols = list(raw.columns) if columns is None else list(columns)
    missing = [c for c in cols if c not in contract]
    if missing:
        raise KeyError(f"no availability rule in data contract for columns: {missing}")
    overrides = max_ages or {}

    days = krx_trading_days(raw)
    src_index = pd.DatetimeIndex(pd.to_datetime(raw.index)).astype("datetime64[ns]")
    pos_t = np.arange(len(days))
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
        # KRX trading days k with obs_date < k <= t
        obs = merged["obs_date"].to_numpy(dtype="datetime64[ns]")
        n_le_d = np.searchsorted(days.to_numpy(), obs, side="right")
        count = (pos_t + 1) - n_le_d
        age = np.maximum(count - _NOMINAL_LAG[rule], 0).astype("float64")
        age[~has_obs] = np.nan
        stale = has_obs & (age > cap)
        value = np.where(has_obs & ~stale, value, np.nan)
        out[col] = value
        out[f"{col}__mask"] = (~has_obs | stale).astype("int8")
        out[f"{col}__age"] = age
    return pd.DataFrame(out, index=days)
