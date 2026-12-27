"""Trades of the fixed rule: event days, fills after the decision, cost, unfinished legs."""
import numpy as np

from src.tchin.evaluation.portfolio import positions
from src.tchin.hr import trade_precision as T


def test_events_are_changes_only():
    pos = positions(np.array([0.0, 0.01, 0.01, 0.001, -0.01, -0.01, 0.01, np.nan]), 0.003)
    b, s = T.events(pos)
    assert b.tolist() == [1, 6] and s.tolist() == [4]


def test_trades_pair_fills_and_subtract_cost():
    pos = np.array([0, 1, 1, 0, 0, 1, 1.0])
    fill = np.array([9, 100, 9, 110, 9, 99, np.nan])
    gain, saved = T.trades(pos, fill, 0.0)
    assert np.allclose(gain, [0.10]) and np.allclose(saved, [110 / 99 - 1])  # the last purchase is still open
    assert np.allclose(T.trades(pos, fill, 0.0015)[0], [1.1 * 0.9985 ** 2 - 1])


def test_measure_reads_only_the_trade_days():
    pos = np.array([0, 1, 1, 0, 0, 1, 1.0])
    y = np.array([-1, 0.01, -1, -0.01, 1, -0.02, 1.0])
    r = T.measure(pos, y, np.arange(100.0, 107), 0.0)
    assert r["buy_next_day_up"] == 0.5 and r["sell_next_day_down"] == 1.0 and r["buy_win"] == 1.0 and r["sell_win"] == 0.0


def test_no_trade_gives_no_precision():
    assert np.isnan(T.measure(np.zeros(5), np.ones(5), np.ones(5), 0.0)["buy_win"])
