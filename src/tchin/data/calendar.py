"""KRX trading calendar derived from the raw wide table.

# REQ: SPEC-§1-01, SPEC-§8.1-05
The reference clock is the KRX trading-day calendar: the forecast cutoff tau_t is KRX trading
day t at 18:00 KST, after the regular close and after-hours trading (SPEC-§1-01 example; design §5).
"""
from __future__ import annotations

import pandas as pd

TARGET_CLOSE_COLUMN = "kr_005930_close"
XKRX_FIRST_SESSION = "2000-01-01"  # exchange_calendars XKRX covers 2000-01-04 onward when started here


def _xkrx_sessions() -> pd.DatetimeIndex:
    import exchange_calendars as xcals

    sessions = xcals.get_calendar("XKRX", start=XKRX_FIRST_SESSION).sessions
    return pd.DatetimeIndex(sessions.tz_localize(None)).astype("datetime64[ns]")


def krx_trading_days(raw: pd.DataFrame) -> pd.DatetimeIndex:
    """Return the sorted KRX trading days: real XKRX sessions on which ``kr_005930_close`` is non-null.

    The source pads KR holidays (e.g. 03-01, 10-03) with volume-0 rows; intersecting with the
    exchange_calendars XKRX session calendar removes them. Real sessions with no trade stay (origin_traded).

    ``raw`` is indexed by source date. Dates that exist only because a US/global series
    traded (KRX holidays) are not trading days. The index must hold calendar dates
    (midnight timestamps, no duplicates).
    """
    if TARGET_CLOSE_COLUMN not in raw.columns:
        raise KeyError(f"{TARGET_CLOSE_COLUMN} is required to derive the KRX calendar")
    index = pd.DatetimeIndex(pd.to_datetime(raw.index))
    if index.tz is not None:
        raise ValueError("raw index must be tz-naive calendar dates (source-market dates)")
    index = index.astype("datetime64[ns]")
    if index.has_duplicates:
        raise ValueError("raw index has duplicate dates")
    if (index != index.normalize()).any():
        raise ValueError("raw index must hold calendar dates (midnight timestamps)")
    days = index[raw[TARGET_CLOSE_COLUMN].notna().to_numpy()]
    days = days[days.isin(_xkrx_sessions())]
    return pd.DatetimeIndex(days.sort_values(), name="trade_date")
