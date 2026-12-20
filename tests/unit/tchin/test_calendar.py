import pandas as pd

from src.tchin.data.calendar import krx_trading_days


def test_krx_trading_days_uses_real_session_calendar():
    # the source pads KR holidays with volume-0 rows; they must not be trading days
    idx = pd.DatetimeIndex(pd.to_datetime(["2000-02-29", "2000-03-01", "2000-03-02",
                                           "2020-09-30", "2020-10-01", "2020-10-05"]), name="trade_date")
    raw = pd.DataFrame({"kr_005930_close": [1.0, 1.0, 2.0, 3.0, 3.0, 4.0]}, index=idx)
    days = krx_trading_days(raw)
    assert pd.Timestamp("2000-03-01") not in days
    assert pd.Timestamp("2020-10-01") not in days
    assert pd.Timestamp("2000-02-29") in days and pd.Timestamp("2020-10-05") in days
    assert days.name == "trade_date"


def test_krx_trading_days_only_dates_present_in_data():
    idx = pd.DatetimeIndex(pd.to_datetime(["2024-07-01", "2024-07-03"]), name="trade_date")
    raw = pd.DataFrame({"kr_005930_close": [1.0, 2.0]}, index=idx)
    assert list(krx_trading_days(raw)) == list(idx)
