"""Point-in-time alignment leakage tests (fixture DataFrames only; no DB, no network).

# REQ: SPEC-§1.2-02, SPEC-§1.2-03, PAPER-§2.2-01, PAPER-§2.2-02, SPEC-§1.2-05, PAPER-§2.2-03
"""
import numpy as np
import pandas as pd
import pytest

from src.tchin.data.calendar import krx_trading_days
from src.tchin.data.point_in_time import AvailabilityRule as R
from src.tchin.data.point_in_time import align_point_in_time


def _raw(rows: dict[str, dict[str, float]]) -> pd.DataFrame:
    """rows: {column: {date_str: value}} -> wide frame indexed by source date."""
    df = pd.DataFrame({c: pd.Series({pd.Timestamp(d): v for d, v in s.items()}) for c, s in rows.items()})
    return df.sort_index()


def _kr_days(*days: str) -> dict[str, float]:
    return {d: 1.0 for d in days}


def test_krx_trading_days_from_samsung_close():
    raw = _raw({"kr_005930_close": {"2021-03-02": 1, "2021-03-04": 1}, "us_nvda_close": {"2021-03-03": 5}})
    days = krx_trading_days(raw)
    assert list(days) == [pd.Timestamp("2021-03-02"), pd.Timestamp("2021-03-04")]


def test_us_same_date_value_not_used():
    raw = _raw({
        "kr_005930_close": _kr_days("2021-03-02", "2021-03-03", "2021-03-04"),
        "us_nvda_close": {"2021-03-02": 100.0, "2021-03-03": 999.0},
    })
    out = align_point_in_time(raw, {"kr_005930_close": R.KR_SAME_DAY, "us_nvda_close": R.US_PREV_SESSION}, max_age=5)
    assert out.loc["2021-03-03", "us_nvda_close"] == 100.0
    assert out.loc["2021-03-04", "us_nvda_close"] == 999.0
    assert out.loc["2021-03-02", "us_nvda_close__mask"] == 1  # nothing strictly earlier


def test_us_holiday_kr_open():
    raw = _raw({
        "kr_005930_close": _kr_days("2021-07-01", "2021-07-02", "2021-07-05", "2021-07-06"),
        "us_nvda_close": {"2021-07-01": 10.0, "2021-07-02": 20.0, "2021-07-06": 30.0},  # US closed 07-05
    })
    out = align_point_in_time(raw, {"kr_005930_close": R.KR_SAME_DAY, "us_nvda_close": R.US_PREV_SESSION}, max_age=5)
    # 07-05 (Mon): latest US session strictly before is 07-02
    assert out.loc["2021-07-05", "us_nvda_close"] == 20.0
    assert out.loc["2021-07-05", "us_nvda_close__age"] == 0
    # 07-06 (Tue): US 07-05 closed -> still 07-02, stale by one KRX day
    assert out.loc["2021-07-06", "us_nvda_close"] == 20.0
    assert out.loc["2021-07-06", "us_nvda_close__age"] >= 1
    # normal case has age 0
    assert out.loc["2021-07-02", "us_nvda_close"] == 10.0
    assert out.loc["2021-07-02", "us_nvda_close__age"] == 0


def test_kr_holiday_rows_absent():
    raw = _raw({
        "kr_005930_close": _kr_days("2021-03-02", "2021-03-04"),  # 03-03 KR holiday (fixture)
        "us_nvda_close": {"2021-03-02": 1.0, "2021-03-03": 2.0, "2021-03-04": 3.0},
    })
    out = align_point_in_time(raw, {"kr_005930_close": R.KR_SAME_DAY, "us_nvda_close": R.US_PREV_SESSION}, max_age=5)
    assert pd.Timestamp("2021-03-03") not in out.index
    assert len(out) == 2
    assert out.loc["2021-03-04", "us_nvda_close"] == 2.0  # US 03-03 session is the latest strictly before


def test_global_lag1():
    raw = _raw({
        "kr_005930_close": _kr_days("2021-03-02", "2021-03-03", "2021-03-04"),
        "fx_usd_krw_close": {"2021-03-02": 1100.0, "2021-03-03": 1110.0, "2021-03-04": 1120.0},
    })
    out = align_point_in_time(raw, {"kr_005930_close": R.KR_SAME_DAY, "fx_usd_krw_close": R.GLOBAL_LAG1}, max_age=5)
    assert out.loc["2021-03-03", "fx_usd_krw_close"] == 1100.0
    assert out.loc["2021-03-04", "fx_usd_krw_close"] == 1110.0
    assert out.loc["2021-03-04", "fx_usd_krw_close__age"] == 0


def test_global_lag1_over_kr_holiday_uses_previous_krx_day_or_earlier():
    raw = _raw({
        "kr_005930_close": _kr_days("2021-03-02", "2021-03-04"),
        "fx_usd_krw_close": {"2021-03-02": 1100.0, "2021-03-03": 1110.0, "2021-03-04": 1120.0},
    })
    out = align_point_in_time(raw, {"kr_005930_close": R.KR_SAME_DAY, "fx_usd_krw_close": R.GLOBAL_LAG1}, max_age=5)
    # d <= previous KRX trading day (03-02) -> 1100, never 03-04's own value
    assert out.loc["2021-03-04", "fx_usd_krw_close"] == 1100.0


def test_night_futures_prev_day():
    raw = _raw({
        "kr_005930_close": _kr_days("2021-03-02", "2021-03-03", "2021-03-04"),
        "futures_kospi200_night_close": {"2021-03-02": 350.0, "2021-03-03": 351.0, "2021-03-04": 352.0},
    })
    out = align_point_in_time(
        raw, {"kr_005930_close": R.KR_SAME_DAY, "futures_kospi200_night_close": R.KR_NIGHT_PREV}, max_age=5
    )
    assert out.loc["2021-03-03", "futures_kospi200_night_close"] == 350.0
    assert out.loc["2021-03-04", "futures_kospi200_night_close"] == 351.0


def test_ust_lag2():
    raw = _raw({
        "kr_005930_close": _kr_days("2021-03-02", "2021-03-03", "2021-03-04", "2021-03-05"),
        "rate_us_10y_ust": {"2021-03-01": 1.0, "2021-03-02": 1.1, "2021-03-03": 1.2, "2021-03-04": 1.3},
    })
    out = align_point_in_time(raw, {"kr_005930_close": R.KR_SAME_DAY, "rate_us_10y_ust": R.UST_LAG2}, max_age=5)
    # calendar day d <= t-2
    assert out.loc["2021-03-03", "rate_us_10y_ust"] == 1.0
    assert out.loc["2021-03-04", "rate_us_10y_ust"] == 1.1
    assert out.loc["2021-03-05", "rate_us_10y_ust"] == 1.2
    assert out.loc["2021-03-04", "rate_us_10y_ust__age"] == 1


def test_kr_same_day():
    raw = _raw({
        "kr_005930_close": {"2021-03-02": 80000.0, "2021-03-03": 81000.0},
        "index_kospi_close": {"2021-03-02": 3000.0, "2021-03-03": 3010.0},
    })
    out = align_point_in_time(raw, {"kr_005930_close": R.KR_SAME_DAY, "index_kospi_close": R.KR_SAME_DAY}, max_age=5)
    assert out.loc["2021-03-03", "index_kospi_close"] == 3010.0
    assert out.loc["2021-03-03", "index_kospi_close__age"] == 0


def test_late_start_series_masked():
    days = ["2018-06-01", "2018-06-04", "2019-03-04", "2019-03-05"]
    raw = _raw({
        "kr_005930_close": _kr_days(*days),
        "us_amd_close": {"2019-03-01": 5.0, "2019-03-04": 6.0},
    })
    out = align_point_in_time(raw, {"kr_005930_close": R.KR_SAME_DAY, "us_amd_close": R.US_PREV_SESSION}, max_age=5)
    assert len(out) == len(days)  # no rows dropped
    early = out.loc["2018-06-01":"2018-06-04"]
    assert (early["us_amd_close__mask"] == 1).all()
    assert early["us_amd_close"].isna().all()
    assert out.loc["2019-03-04", "us_amd_close__mask"] == 0
    assert out.loc["2019-03-04", "us_amd_close"] == 5.0


def test_age_cap_no_unlimited_ffill():
    days = pd.bdate_range("2021-03-01", periods=12).strftime("%Y-%m-%d").tolist()
    raw = _raw({
        "kr_005930_close": _kr_days(*days),
        "index_kospi_close": {days[0]: 3000.0},  # one observation, then silence
    })
    contract = {"kr_005930_close": R.KR_SAME_DAY, "index_kospi_close": R.KR_SAME_DAY}
    out = align_point_in_time(raw, contract, max_age=5)
    col = out["index_kospi_close"]
    assert col.iloc[0] == 3000.0
    assert col.iloc[1:6].eq(3000.0).all()  # age 1..5 still carried
    assert out["index_kospi_close__age"].iloc[5] == 5
    assert col.iloc[6:].isna().all()  # age 6.. -> NaN
    assert out["index_kospi_close__mask"].iloc[6:].eq(1).all()
    assert out["index_kospi_close__mask"].iloc[:6].eq(0).all()


def test_per_column_max_age_overrides_default():
    days = pd.bdate_range("2021-03-01", periods=8).strftime("%Y-%m-%d").tolist()
    raw = _raw({"kr_005930_close": _kr_days(*days), "index_kospi_close": {days[0]: 3000.0}})
    contract = {"kr_005930_close": R.KR_SAME_DAY, "index_kospi_close": R.KR_SAME_DAY}
    out = align_point_in_time(raw, contract, max_age=5, max_ages={"index_kospi_close": 2})
    assert out["index_kospi_close"].iloc[:3].eq(3000.0).all()
    assert out["index_kospi_close"].iloc[3:].isna().all()
    # column without an override uses the default
    assert out["kr_005930_close__mask"].eq(0).all()


def test_every_column_has_rule():
    raw = _raw({"kr_005930_close": _kr_days("2021-03-02"), "mystery_col": {"2021-03-02": 1.0}})
    with pytest.raises(KeyError, match="mystery_col"):
        align_point_in_time(raw, {"kr_005930_close": R.KR_SAME_DAY}, max_age=5)


def test_unused_future_values_cannot_change_past_rows():
    """Perturbing every raw value at or after date t must not change row t (no look-ahead)."""
    days = pd.bdate_range("2021-03-01", periods=10).strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(0)
    cols = {
        "kr_005930_close": R.KR_SAME_DAY,
        "us_nvda_close": R.US_PREV_SESSION,
        "fx_usd_krw_close": R.GLOBAL_LAG1,
        "futures_kospi200_night_close": R.KR_NIGHT_PREV,
        "rate_us_10y_ust": R.UST_LAG2,
    }
    raw = pd.DataFrame(rng.random((10, len(cols))) + 1, index=pd.to_datetime(days), columns=list(cols))
    base = align_point_in_time(raw, cols, max_age=5)
    t = pd.Timestamp(days[5])
    pert = raw.copy()
    pert.loc[pert.index >= t, [c for c in cols if c != "kr_005930_close"]] = 1e6
    out = align_point_in_time(pert, cols, max_age=5)
    value_cols = list(cols)
    # US/global/night/UST values in row t come strictly from before t (KR_SAME_DAY excluded: it may use d == t)
    for c in value_cols[1:]:
        assert out.loc[t, c] == base.loc[t, c], c
