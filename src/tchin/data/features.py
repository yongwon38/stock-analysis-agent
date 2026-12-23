"""Feature transforms and multi-horizon targets (no fitting; scaling happens inside training folds).

# REQ: SPEC-§1-04, SPEC-§1.1-01~07, PAPER-§2.1-08~11, SPEC-§1.2-04, SPEC-§1.2-06
Every return/difference is computed on a series' OWN observation sequence: the change between consecutive
distinct source observations (keyed by ``__obs_date``), placed on row t only when the observation is
fresh (``__age == 0``) and new versus the previous row. A repeated carried value (US holiday, stalled
series) yields NaN with ``<feature>__mask = 1`` and is never read as a zero return (SPEC-§1.2-04).

Continuous-futures columns (``futures_roll`` in configs/features.yaml) additionally get the returns of the
roll-day observation and of the first observation after an estimated roll date set to NaN (mask 1), because a
contract switch moves the continuous price without a market move (SPEC-§1.1-06, PAPER-§2.1-11).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DEFAULT_FEATURES_PATH = "configs/features.yaml"
TARGET_CLOSE = "kr_005930_close"
TARGET_PREFIX = "kr_005930"
EXCLUDED_SUFFIXES = ("__obs_date",)
_KIND_SUFFIX = {"logret": "ret", "logvol": "dvol", "diff": "diff"}


@dataclass(frozen=True)
class FeaturesConfig:
    version: int
    max_age_default: int
    realized_vol_window: int
    min_source_observations: int
    columns: tuple[str, ...]
    level_columns: frozenset[str]
    # REQ: SPEC-§1.1-05, PAPER-§2.1-10 (DEVIATIONS.md): columns removed from the inputs by an approved deviation
    deviation_excluded_columns: tuple[str, ...] = ()
    # REQ: SPEC-§1.1-06, PAPER-§2.1-11: continuous-futures column -> roll rule kind (see roll_dates)
    futures_roll: dict[str, str] = field(default_factory=dict)
    # REQ: SPEC-§1.1-04: feature name -> (asset close column, market close column)
    excess_return_features: dict[str, tuple[str, str]] = field(default_factory=dict)


def load_features_config(path: str | Path = DEFAULT_FEATURES_PATH) -> FeaturesConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = FeaturesConfig(
        version=int(raw["version"]),
        max_age_default=int(raw["max_age_default"]),
        realized_vol_window=int(raw["realized_vol_window"]),
        min_source_observations=int(raw["min_source_observations"]),
        columns=tuple(raw["columns"]),
        level_columns=frozenset(raw["level_columns"]),
        deviation_excluded_columns=tuple(raw.get("deviation_excluded_columns") or ()),
        futures_roll={str(k): str(v) for k, v in (raw.get("futures_roll") or {}).items()},
        excess_return_features={str(k): (str(v["asset"]), str(v["market"]))
                                for k, v in (raw.get("excess_return_features") or {}).items()},
    )
    clash = set(cfg.deviation_excluded_columns) & (set(cfg.columns) | set(cfg.level_columns))
    if clash:
        raise ValueError(f"deviation-excluded columns still configured as inputs: {sorted(clash)}")
    for col, kind in cfg.futures_roll.items():
        if col not in cfg.columns or kind not in ROLL_KINDS:
            raise ValueError(f"futures_roll entry {col}: {kind} is not a configured column / known roll rule")
    for name, (asset, market) in cfg.excess_return_features.items():
        if asset not in cfg.columns or market not in cfg.columns:
            raise ValueError(f"excess return feature {name}: {asset} / {market} must be configured columns")
    return cfg


# ---------------------------------------------------------------- futures roll dates

ROLL_KINDS: tuple[str, ...] = ("wti", "brent", "natural_gas", "gold", "copper")
_GOLD_MONTHS = frozenset({1, 3, 5, 7, 9, 11})
_COPPER_MONTHS = frozenset({2, 4, 6, 8, 11})
_XNYS_START = "1990-01-01"


@lru_cache(maxsize=1)
def _xnys_sessions() -> pd.DatetimeIndex:
    import exchange_calendars as xcals

    sessions = xcals.get_calendar("XNYS", start=_XNYS_START).sessions
    return pd.DatetimeIndex(sessions.tz_localize(None) if sessions.tz is not None else sessions).normalize()


def roll_dates(kind: str, start, end) -> pd.DatetimeIndex:
    """Estimated roll dates of a continuous-futures series in [start, end] (business day = XNYS session).

    # REQ: SPEC-§1.1-06, PAPER-§2.1-11 (user decision 2026-12-23). Estimates from the contracts' expiry rules:
    - wti: every month, the 3rd session before the 25th; the 4th if the 25th is not a session.
    - brent: every month, the last session.
    - natural_gas: every month, the 3rd session before the 1st of the next month.
    - gold: the last session of Jan, Mar, May, Jul, Sep, Nov.
    - copper: the last session of Feb, Apr, Jun, Aug, Nov.
    """
    if kind not in ROLL_KINDS:
        raise ValueError(f"unknown roll rule {kind!r}; expected one of {ROLL_KINDS}")
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if end < start:
        return pd.DatetimeIndex([])
    sessions = _xnys_sessions()
    if start < sessions[0] or end + pd.offsets.MonthBegin(2) > sessions[-1]:
        raise ValueError(f"XNYS calendar does not cover {start.date()}..{end.date()} plus the next month")
    out = []
    for month in pd.period_range(start.to_period("M"), end.to_period("M"), freq="M"):
        first = month.start_time.normalize()
        nxt = (month + 1).start_time.normalize()
        in_month = sessions[(sessions >= first) & (sessions < nxt)]
        if kind == "wti":
            d25 = first + pd.Timedelta(days=24)
            before = sessions[sessions < d25]
            r = before[-3] if d25 in sessions else before[-4]
        elif kind == "natural_gas":
            r = sessions[sessions < nxt][-3]
        elif kind == "brent" or (kind == "gold" and month.month in _GOLD_MONTHS) or (
                kind == "copper" and month.month in _COPPER_MONTHS):
            r = in_month[-1]
        else:
            continue
        if start <= r <= end:
            out.append(r)
    return pd.DatetimeIndex(out)


def roll_return_rows(pit: pd.DataFrame, column: str, kind: str) -> pd.Series:
    """True on rows carrying the observation of a roll date or the first observation after a roll date.

    Observations are the series' distinct valid source observations (``__obs_date``). Roll dates outside the
    observation range [first, last observation] are ignored.
    """
    obs_date = pd.to_datetime(pit[f"{column}__obs_date"])
    valid = (pit[f"{column}__mask"] == 0) & obs_date.notna() & pit[column].notna()
    distinct = pd.DatetimeIndex(obs_date[valid].dt.normalize().unique()).sort_values()
    if distinct.empty:
        return pd.Series(False, index=pit.index)
    hit = []
    for r in roll_dates(kind, distinct[0], distinct[-1]):
        if r in distinct:
            hit.append(r)  # the roll-day observation
        later = distinct[distinct > r]
        if len(later):
            hit.append(later[0])  # the first observation after the roll date
    return obs_date.dt.normalize().isin(pd.DatetimeIndex(hit)) & valid


def change_kind(column: str) -> str | None:
    """How the change feature of a source column is computed (None: level only)."""
    if column.endswith("_volume"):
        return "logvol"  # log1p difference
    if column.startswith(("rate_", "sentiment_")):
        return "diff"  # rates, spreads, Fear & Greed: first difference
    if column.startswith("risk_"):
        return None  # derived volatility level
    return "logret"  # prices, indexes, FX, commodities, VIX: log return


def _transform(kind: str, value: pd.Series, prev: pd.Series) -> pd.Series:
    if kind == "logret":
        ok = (value > 0) & (prev > 0)  # non-positive prices (e.g. WTI 2020) have no log return
        return pd.Series(np.where(ok, np.log(value.where(ok) / prev.where(ok)), np.nan), index=value.index)
    if kind == "logvol":
        ok = (value >= 0) & (prev >= 0)
        return pd.Series(np.where(ok, np.log1p(value.where(ok)) - np.log1p(prev.where(ok)), np.nan),
                         index=value.index)
    if kind == "diff":
        return value - prev
    raise ValueError(kind)


NO_TRADE_PREFIXES = ("kr_005930", "kr_000660")  # KR stocks with a volume column


def traded_rows(pit: pd.DataFrame, column: str) -> pd.Series | None:
    """True where the stock traded (volume > 0). None for series without a volume companion.

    # REQ: SPEC-§1.2-04 A row with volume 0 or NaN is a non-trading carry (e.g. the 2018-04-30..05-03
    split halt), not a new observation: its repeated close must not become a zero return.
    """
    for p in NO_TRADE_PREFIXES:
        if column.startswith(p + "_") and f"{p}_volume" in pit.columns:
            vol = pit[f"{p}_volume"]
            traded = vol.notna() & (vol > 0) & (pit[f"{p}_volume__mask"] == 0)
            # Duplicate source row (open/high/low/close/volume, whichever exist, all equal to the previous
            # row's) is a padded copy, not a trade. Equal OHLC with a different volume stays real.
            fields = [f"{p}_{x}" for x in ("open", "high", "low", "close", "volume") if f"{p}_{x}" in pit.columns]
            dup = pd.Series(True, index=pit.index)
            for fld in fields:
                v = pit[fld]
                dup &= v.notna() & (v == v.shift(1))
            return traded & ~dup
    return None


def observation_change(pit: pd.DataFrame, column: str, kind: str) -> pd.Series:
    """Change between consecutive distinct observations of ``column``; NaN on stale/repeated rows.

    On no-trade rows (see :func:`traded_rows`) the change is NaN; the next traded row is compared against
    the last traded observation, so the multi-day move is kept."""
    value = pit[column]
    obs_date = pit[f"{column}__obs_date"]
    age = pit[f"{column}__age"]
    valid = (pit[f"{column}__mask"] == 0) & obs_date.notna() & value.notna()
    traded = traded_rows(pit, column)
    if traded is not None:
        valid = valid & traded
    distinct = pd.DataFrame({"obs_date": obs_date[valid], "v": value[valid]}).drop_duplicates("obs_date")
    prev_by_obs = pd.Series(distinct["v"].shift(1).to_numpy(), index=pd.DatetimeIndex(distinct["obs_date"]))
    prev = pd.Series(obs_date.map(prev_by_obs).to_numpy(dtype="float64"), index=pit.index)
    is_new = valid & ~obs_date.duplicated(keep="first")
    place = is_new & (age == 0) & prev.notna()
    change = _transform(kind, value.where(place), prev.where(place))
    return change.where(place)


def make_features(pit: pd.DataFrame, cfg: FeaturesConfig, report: dict | None = None,
                  target_error_rows: pd.Series | None = None) -> pd.DataFrame:
    """Feature matrix on KRX days: levels (macro only), observation-sequence changes, masks, ages.

    ``report`` (optional dict) receives ``roll_masked_returns``: per ``futures_roll`` column, the number of
    returns set to NaN by the roll rule (0 for columns absent from ``pit``). ``target_error_rows`` (panel only)
    marks days whose price move is a data error: the asset's price returns are NaN there, mask 1.
    """
    out: dict[str, pd.Series] = {}
    roll_counts = {col: 0 for col in cfg.futures_roll}
    for col in cfg.columns:
        if f"{col}__mask" not in pit.columns:
            continue
        if col in cfg.level_columns:
            out[col] = pit[col]
        out[f"{col}__mask"] = pit[f"{col}__mask"]
        out[f"{col}__age"] = pit[f"{col}__age"]
        kind = change_kind(col)
        if kind is not None:
            name = f"{col}__{_KIND_SUFFIX[kind]}"
            change = observation_change(pit, col, kind)
            if col in cfg.futures_roll:
                # REQ: SPEC-§1.1-06, PAPER-§2.1-11 — roll-day and next-observation returns -> NaN, mask 1
                rows = roll_return_rows(pit, col, cfg.futures_roll[col])
                roll_counts[col] = int((rows & change.notna()).sum())
                change = change.where(~rows)
            if target_error_rows is not None and kind == "logret" and col.startswith(TARGET_PREFIX):
                change = change.where(~target_error_rows)
            out[name] = change
            out[f"{name}__mask"] = change.isna().astype("int8")
    _add_target_asset_features(pit, cfg, out)
    _add_excess_return_features(cfg, out)
    if report is not None:
        report["roll_masked_returns"] = roll_counts
    return pd.DataFrame(out, index=pit.index)


def _add_excess_return_features(cfg: FeaturesConfig, out: dict[str, pd.Series]) -> None:
    """Asset log return minus market log return on the same KRX day t (each on its own observation sequence).

    # REQ: SPEC-§1.1-04 (user decision 2026-12-23). NaN with mask 1 when either return is NaN; the asset
    return is already NaN on its no-trade days (traded_rows), so those rows are NaN too.
    """
    for name, (asset, market) in cfg.excess_return_features.items():
        a, m = out.get(f"{asset}__ret"), out.get(f"{market}__ret")
        if a is None or m is None:
            continue
        ex = a - m
        out[name] = ex
        out[f"{name}__mask"] = ex.isna().astype("int8")


def _add_target_asset_features(pit: pd.DataFrame, cfg: FeaturesConfig, out: dict[str, pd.Series]) -> None:
    # REQ: SPEC-§1.1-01 (Samsung OHLCV, daily log return, volume change, realized volatility)
    p = TARGET_PREFIX
    need = [f"{p}_{f}" for f in ("open", "high", "low", "close")]
    if all(f"{c}__mask" in pit.columns for c in need):
        o, h, l, c = (pit[x] for x in need)
        same_day = sum(pit[f"{x}__mask"] for x in need) == 0
        traded = traded_rows(pit, need[0])
        if traded is not None:
            same_day = same_day & traded
        ok_hl = same_day & (h > 0) & (l > 0)
        ok_co = same_day & (c > 0) & (o > 0)
        hl = pd.Series(np.where(ok_hl, np.log(h.where(ok_hl) / l.where(ok_hl)), np.nan), index=pit.index)
        co = pd.Series(np.where(ok_co, np.log(c.where(ok_co) / o.where(ok_co)), np.nan), index=pit.index)
        for name, s in ((f"{p}__log_hl", hl), (f"{p}__log_co", co)):
            out[name] = s
            out[f"{name}__mask"] = s.isna().astype("int8")
    ret = out.get(f"{TARGET_CLOSE}__ret")
    if ret is not None:
        # REQ: SPEC-§1.1-01 realized volatility: 20-trading-day rolling std of the Samsung log return,
        # using returns up to and including day t only (causal; no centered window, no future rows).
        w = cfg.realized_vol_window
        # Only real returns count: no-trade rows (NaN return) are skipped. On such rows rv carries the last
        # value with mask=1 and an age (rows since the last real return); beyond max_age it is NaN
        # (no unlimited forward fill, SPEC-§1.2-05).
        has_ret = ret.notna()
        rv = ret.dropna().rolling(w).std().reindex(ret.index).ffill()
        grp = has_ret.cumsum()
        age = (~has_ret).groupby(grp).cumsum().astype("float64").where(grp > 0)
        rv = rv.where(age <= cfg.max_age_default)
        out[f"{p}__rv{w}"] = rv
        out[f"{p}__rv{w}__age"] = age
        out[f"{p}__rv{w}__mask"] = ((age > 0) | rv.isna()).astype("int8")


def select_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Columns usable as model inputs: numeric, not a target (``y_h*``), not metadata by suffix rule."""
    chosen = []
    for col in frame.columns:
        if col.endswith(EXCLUDED_SUFFIXES) or col.startswith("y_h") or col == "origin_traded":
            continue
        if not pd.api.types.is_numeric_dtype(frame[col]):
            continue
        chosen.append(col)
    return chosen


def make_targets(close: pd.Series, horizons, traded: pd.Series | None = None) -> pd.DataFrame:
    """``y_h{h} = log(P_{t+h} / P_t)`` on the row index; NaN where t+h does not exist.

    ``traded`` (bool per row): when given, a label is NaN whenever row t or row t+h is a no-trade row,
    because a stale carry is not the true price P (SPEC-§1-03).
    """
    # REQ: SPEC-§1-03 (P = split-adjusted, not dividend-adjusted, close)
    cols = {}
    for h in horizons:
        y = np.log(close.shift(-h) / close)
        if traded is not None:
            ok = traded.astype(bool) & traded.astype(bool).shift(-h, fill_value=False)
            y = y.where(ok)
        cols[f"y_h{h}"] = y
    return pd.DataFrame(cols, index=close.index)
