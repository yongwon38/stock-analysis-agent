import numpy as np
import pandas as pd
import pytest

from src.tchin.hr.after_hours import account


def prices(open_, close):
    return pd.DataFrame({"open": open_, "close": close}, index=pd.bdate_range("2020-01-01", periods=len(close)), dtype=float)


PX = prices([100, 105, 118, 130], [100, 110, 121, 133.1])


def test_buys_at_the_close_of_the_signal_day():
    # Signal after day 1 (close 110), sold at the last close.
    a = account(PX, np.array([0.0, 1, 1, 1]), 0.0, "close")["equity"]
    assert a == pytest.approx([1, 1, 1.1, 1.21, 1.21])


def test_cost_is_paid_on_both_sides():
    a = account(PX, np.array([0.0, 1, 0, 0]), 0.01, "close")["equity"]
    assert a[-1] == pytest.approx(1.1 * 0.99**2, rel=2e-4)


def test_later_prices_do_not_change_earlier_equity():
    pos, other = np.array([1.0, 0, 1, 1]), PX.copy()
    other.iloc[3] = [50, 40]
    assert account(PX, pos, 0.001, "close")["equity"][:3] == pytest.approx(account(other, pos, 0.001, "close")["equity"][:3])


def test_no_trade_on_a_day_without_trading():
    q = prices([100, np.nan, 118, 130], [100, 110, 121, 133.1])
    # The order of day 1 cannot fill (no trading); it waits for the close of day 2.
    a = account(q, np.array([0.0, 1, 1, 1]), 0.0, "close")["equity"]
    assert a == pytest.approx([1, 1, 1, 1.1, 1.1])


def test_half_is_the_mean_of_the_two_accounts():
    pos = np.array([1.0, 0, 1, 1])
    a, b, c = (account(PX, pos, 0.0, f)["equity"] for f in ("close", "open", "half"))
    assert c == pytest.approx((a + np.append(b, b[-1])) / 2)
