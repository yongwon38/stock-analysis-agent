"""Quant-style evaluation (design §8.9).

# REQ: SPEC-§8.1-11, SPEC-§8.1-12, SPEC-§1.2-02, SPEC-§1.2-07, PAPER-§7.2-06
"""
import numpy as np
import pandas as pd
import pytest

from src.tchin.evaluation import backtest as bt
from src.tchin.evaluation import portfolio as pf


def market(n=120, s=3, seed=0, flat=None):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, s)), axis=0))
    o = np.vstack([c[:1], c[:-1]]) * np.exp(rng.normal(0, 0.005, (n, s)))
    cols = [f"S{i}" for i in range(s)]
    return pd.DataFrame(o, days, cols), pd.DataFrame(c, days, cols)


@pytest.mark.parametrize("h", [1, 5, 20])
@pytest.mark.parametrize("cost", [0.0, 0.0015])
def test_all_or_nothing_weights_reproduce_the_old_simulation(h, cost):
    o, c = market(s=1)
    o.iloc[[30, 31], 0], c.iloc[[30, 31], 0] = np.nan, np.nan  # a halt defers the trade
    sig = np.random.default_rng(1).integers(0, 2, len(o)).astype(float)
    sig[50] = np.nan
    old = bt.simulate(o.to_numpy()[:, 0], c.ffill().to_numpy()[:, 0], sig, h, cost)
    new = pf.simulate(pf.make_market(o, c), sig[:, None], h, cost)
    np.testing.assert_allclose(new["equity"], old["equity"], rtol=1e-3 if cost else 1e-10)
    np.testing.assert_allclose(new["exposure"][1:-1] > 0, old["exposure"][1:-1] > 0)


def test_later_signals_never_change_earlier_values():
    m = pf.make_market(*market())
    w = np.random.default_rng(2).dirichlet(np.ones(3), 120)
    w2 = w.copy()
    w2[60:] = w[60:, ::-1]
    a, b = (pf.simulate(m, x, 5)["equity"] for x in (w, w2))
    np.testing.assert_array_equal(a[:61], b[:61])
    assert not np.allclose(a[62:], b[62:])


def test_equal_weight_matches_hand_calculation_and_cost_lowers_it():
    o = pd.DataFrame({"A": [10, 10, 11, 12.0], "B": [10, 20, 20, 10.0]}, pd.bdate_range("2020-01-01", periods=4))
    m = pf.make_market(o, o * 1.0)
    w = np.full((4, 2), 0.5)
    # day 1: buy half each; day 2: A 1.1, B 1.0 -> 1.05, rebalanced; day 3: A 12/11, B 1/2
    e = pf.simulate(m, w, 1)["equity"]
    np.testing.assert_allclose(e, [1, 1, 1.05, 1.05 * (12 / 11 + 0.5) / 2])
    assert pf.simulate(m, w, 1, 0.01)["equity"][-1] < e[-1]


def test_delisted_stock_keeps_its_last_loss_and_returns_to_cash():
    o, c = market(40, 2)
    c.iloc[20, 0] = c.iloc[19, 0] * 0.1          # the last trade is a crash
    o.iloc[20, 0] = c.iloc[20, 0]
    o.iloc[21:, 0] = c.iloc[21:, 0] = np.nan
    m = pf.make_market(o, c)
    w = np.tile([1.0, 0.0], (40, 1))
    w[21:] = np.nan
    r = pf.simulate(m, w, 5)
    assert r["equity"][20] < 0.2 * r["equity"][19]
    assert r["equity"][-1] == pytest.approx(r["equity"][20]) and r["exposure"][25] == 0


def test_price_errors_are_flat_and_bad_opens_are_ignored():
    o, c = market(30, 1)
    c.iloc[10:, 0] *= 50
    o.iloc[10:, 0] *= 50
    flat = pd.DataFrame(False, c.index, c.columns)
    flat.iloc[10, 0] = True
    m = pf.make_market(o, c, flat)
    assert m.gap[10, 0] == 0 and m.day[10, 0] == 0 and np.abs(m.gap).max() < 0.1
    o.iloc[15, 0] /= 50
    m = pf.make_market(o, c, flat)
    assert m.gap[15, 0] == 0 and abs(m.day[15, 0]) < 0.2


def test_top_fifth_uses_only_stocks_traded_that_day():
    o, c = market(5, 10)
    o.iloc[2, 9], c.iloc[2, 9] = np.nan, np.nan
    m = pf.make_market(o, c)
    score = pd.DataFrame(np.tile(np.arange(10.0), (5, 1)), c.index, c.columns)
    w = pf.top_weights(score, m)
    assert np.flatnonzero(w[1]).tolist() == [8, 9] and np.flatnonzero(w[2]).tolist() == [7, 8]
    np.testing.assert_allclose(w.sum(axis=1), 1)
    assert (pf.top_weights(score, m, everyone=True)[1] == 0.1).all()


def test_weight_rule():
    w = pf.mean_variance_weight([0.01, -0.5, 0.5, np.nan], [0.1] * 4, [5.0] * 4)
    var = 0.01 * 5 / 3
    np.testing.assert_allclose(w, [(0.01 + var / 2) / (3 * var), 0, 1, np.nan])
    assert np.isfinite(pf.mean_variance_weight([0.0], [0.1], [1.5])).all()


def test_luck_adjustment_and_verdicts():
    rng = np.random.default_rng(0)
    bench = np.cumprod(np.r_[1, 1 + rng.normal(0.0003, 0.01, 4000)])
    rb = pf.daily_returns(bench)

    def row(alpha, seed):
        r = 0.8 * rb + alpha + np.random.default_rng(seed).normal(0, 0.005, len(rb))
        e = np.cumprod(np.r_[1, 1 + r])
        return pf.summarize({"equity": e, "exposure": np.ones(len(e)), "turnover": 0.0}, bench, 1)

    rows = [row(0.0008, 1), *(row(0.0, s) for s in range(2, 30)), row(-0.0005, 40),
            pf.summarize({"equity": bench, "exposure": np.ones(len(bench)), "turnover": 0.0}, bench, 1)]
    pf.add_luck_and_verdict(rows)
    assert rows[0]["verdict"] == "reliable" and rows[0]["beta"] == pytest.approx(0.8, abs=0.03)
    assert rows[0]["alpha"] == pytest.approx(0.0008 * 252, rel=0.25)
    assert rows[-2]["verdict"] == "worse" and rows[-1]["verdict"] == "same" and rows[0]["n_trials"] == 30
    assert all(r["verdict"] != "reliable" for r in rows[1:])
    assert pf.expected_max_sharpe(np.array([0.0, 0.01] * 50)) > pf.expected_max_sharpe(np.array([0.0, 0.01] * 3))


def test_rank_ic_sign_and_missing_outcomes():
    days = pd.bdate_range("2020-01-01", periods=60)
    f = pd.DataFrame(np.random.default_rng(0).standard_normal((60, 20)), days)
    y = f + np.random.default_rng(1).standard_normal((60, 20))
    y.iloc[0, :18] = np.nan
    r = pf.rank_ic(f, y, 1)
    assert 0.5 < r["rank_ic"] < 0.9 and r["rank_ic_t"] > 5 and r["quintile_spread"] > 0 and r["ic_days"] == 59
