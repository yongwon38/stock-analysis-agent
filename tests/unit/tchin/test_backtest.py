"""Research profit simulation (design §8.8).

# REQ: SPEC-§8.1-11, SPEC-§8.1-12, SPEC-§1.2-02, SPEC-§8.1-04
"""
import numpy as np
import pandas as pd
import pytest

from src.tchin.evaluation.backtest import START_CAPITAL, evaluate, evaluate_year, simulate

O = np.array([10.0, 10.0, 11.0, 12.0, 9.0, 9.9])
C = np.array([10.0, 10.5, 11.5, 11.0, 9.5, 9.9])


def test_one_day_rule_trades_at_next_open():
    # signal after day 0 buys at open 1 (10), signal after day 1 sells at open 2 (11), day 3 buys at open 4 (9)
    r = simulate(O, C, np.array([1, 0, 0, 1, 1, np.nan]), h=1)
    np.testing.assert_allclose(r["equity"], [1, 1.05, 1.1, 1.1, 1.1 * 9.5 / 9, 1.1 * 9.9 / 9])
    np.testing.assert_allclose(r["trips"], [0.1, 0.1])
    assert r["n_trades"] == 4


def test_always_up_equals_buy_and_hold_for_any_horizon():
    for h in (1, 2, 3):
        r = simulate(O, C, np.ones(6), h)
        assert r["equity"][-1] == pytest.approx(9.9 / 10)
        assert r["n_trades"] == 2 * h  # one entry and one exit per tranche


def test_never_up_stays_in_cash():
    r = simulate(O, C, np.zeros(6), 2)
    assert (r["equity"] == 1).all() and r["n_trades"] == 0


def test_signal_changes_only_later_equity():
    rng = np.random.default_rng(0)
    o = np.exp(np.cumsum(rng.normal(0, 0.02, 80)))
    s = rng.integers(0, 2, 80).astype(float)
    s2 = s.copy()
    s2[50:] = 1 - s2[50:]
    for h in (1, 5):
        a, b = simulate(o, o, s, h)["equity"], simulate(o, o, s2, h)["equity"]
        np.testing.assert_array_equal(a[:51], b[:51])
        assert not np.allclose(a[51:], b[51:])


def test_tranches_follow_their_own_schedule():
    # h=2: tranche 0 decides on signals 0, 2, 4; tranche 1 on 0 (start), 1, 3
    r = simulate(O, C, np.array([1, 0, 1, 1, 1, np.nan]), h=2)
    t0 = 9.9 / 10
    t1 = 11 / 10 * 9.9 / 9
    assert r["equity"][-1] == pytest.approx((t0 + t1) / 2)


def test_halted_day_defers_the_trade_and_cost_applies():
    o = O.copy()
    o[1] = np.nan
    r = simulate(o, C, np.array([1, 1, 1, 1, 1, np.nan]), 1)
    assert r["equity"][-1] == pytest.approx(9.9 / 11)
    c = simulate(O, C, np.ones(6), 1, cost_per_side=0.01)
    assert c["equity"][-1] == pytest.approx(0.99 * 9.9 / 10 * 0.99)


def test_evaluate_uses_one_common_window():
    d = pd.bdate_range("2020-01-01", periods=40)
    px = pd.DataFrame({"open": np.linspace(10, 14, 40), "close": np.linspace(10, 14, 40)}, index=d)
    pred = pd.concat([pd.DataFrame({"model": "m", "horizon": 1, "date": d[:38], "loc": 1.0}),
                      pd.DataFrame({"model": "m", "horizon": 5, "date": d[:30], "loc": 1.0})])
    t, info = evaluate(pred, px)
    assert info["end"] == str(d[30].date())
    assert t["final_krw"].nunique() == 1 or np.allclose(t["final_krw"], t["final_krw"].iloc[0])
    with pytest.raises(ValueError):
        evaluate(pred[pred["horizon"] == 1].assign(date=d[-38:]), px)


def test_year_restarts_with_the_start_capital_and_drops_incomplete_horizons():
    idx = pd.bdate_range("2023-01-02", "2024-12-18")
    price = np.linspace(200.0, 100.0, len(idx))
    px = pd.DataFrame({"open": price, "close": price}, index=idx)
    pred = pd.concat([pd.DataFrame({"model": m, "horizon": h, "date": idx[: len(idx) - h], "loc": v})
                      for h in (1, 60) for m, v in (("up", 1.0), ("down", -1.0))])
    curves = {}
    t, info = evaluate_year(pred, px, 2024, curves)
    t = t.set_index(["model", "horizon"])
    assert info["start"][:4] == "2024" and set(t.index) == {("buy_and_hold", 0), ("up", 1), ("down", 1)}
    assert t.loc[("down", 1), "final_krw"] == START_CAPITAL
    assert t.loc[("up", 1), "final_krw"] == t.loc[("buy_and_hold", 0), "final_krw"] < START_CAPITAL
    assert 60 in set(evaluate_year(pred, px, 2023)[0]["horizon"])
