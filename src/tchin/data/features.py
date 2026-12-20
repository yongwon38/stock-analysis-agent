"""Feature transforms and multi-horizon targets (no fitting; scaling happens inside training folds).

# REQ: SPEC-§1-04, SPEC-§1.1-01~07, PAPER-§2.1-08~11, SPEC-§1.2-04, SPEC-§1.2-06
Every return/difference is computed on a series' OWN observation sequence: the change between consecutive
distinct source observations (keyed by ``__obs_date``), placed on row t only when the observation is
fresh (``__age == 0``) and new versus the previous row. A repeated carried value (US holiday, stalled
series) yields NaN with ``<feature>__mask = 1`` and is never read as a zero return (SPEC-§1.2-04).
"""
from __future__ import annotations

from dataclasses import dataclass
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


def load_features_config(path: str | Path = DEFAULT_FEATURES_PATH) -> FeaturesConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return FeaturesConfig(
        version=int(raw["version"]),
        max_age_default=int(raw["max_age_default"]),
        realized_vol_window=int(raw["realized_vol_window"]),
        min_source_observations=int(raw["min_source_observations"]),
        columns=tuple(raw["columns"]),
        level_columns=frozenset(raw["level_columns"]),
    )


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


def make_features(pit: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Feature matrix on KRX days: levels (macro only), observation-sequence changes, masks, ages."""
    out: dict[str, pd.Series] = {}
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
            out[name] = change
            out[f"{name}__mask"] = change.isna().astype("int8")
    _add_target_asset_features(pit, cfg, out)
    return pd.DataFrame(out, index=pit.index)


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
