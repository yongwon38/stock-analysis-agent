"""Relative returns: tradable label, no look-ahead, daily-neutral target, stages that find a planted pair, fixed conditions."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.tchin.evaluation import portfolio as pf
from src.tchin.hr import relative as R
from src.tchin.ra import run as rr

CFG = rr.load_config(R.CONFIG)


def prices(seed=0, n=400, S=8):
    rng, days = np.random.default_rng(seed), pd.bdate_range("2010-01-04", periods=n)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, S)), 0)), index=days, columns=[f"s{i}" for i in range(S)])
    return close.shift(1).fillna(100) * np.exp(rng.normal(0, 0.005, (n, S))), close


def test_label_is_open_to_open_and_starts_the_next_day():
    o, c = prices()
    got = R.forward_return(pf.make_market(o, c), 20)
    assert np.allclose(got[100], o.iloc[121] / o.iloc[101] - 1) and np.isnan(got[-21:]).all() and np.isfinite(got[-22]).all()


def test_label_of_a_delisted_stock_ends_at_its_last_price():
    o, c = prices()
    o.iloc[111:, 0] = c.iloc[111:, 0] = np.nan
    got = R.forward_return(pf.make_market(o, c), 20)
    assert np.isclose(got[100, 0], c.iloc[110, 0] / o.iloc[101, 0] - 1)


def test_target_is_neutral_and_example_holds():
    ret = np.array([[0.02, -0.01, -0.08, -0.05, -0.03, 0.5]])
    live = np.array([[True] * 5 + [False]])
    y = R.relative(ret, live, 3.0)
    x = ret[0, :5] + 0.03
    assert np.isnan(y[0, 5]) and np.allclose(y[0, :5], x / np.sqrt((x ** 2).mean())) and y[0, 1] > 0 > ret[0, 1]


def test_inputs_use_the_past_only():
    o, c = prices()
    v = np.abs(np.random.default_rng(1).normal(1e9, 1e8, c.shape))
    a = R.stock_inputs(pf.make_market(o, c), v)
    o2, c2, v2 = o.copy(), c.copy(), v.copy()
    o2.iloc[301:] *= 1.1
    c2.iloc[301:] *= 1.2
    v2[301:] *= 5
    b = R.stock_inputs(pf.make_market(o2, c2), v2)
    assert set(a) == set(CFG["inputs"]["stock"])
    for k in a:
        assert np.array_equal(a[k][:301], b[k][:301], equal_nan=True), k
        assert np.isfinite(a[k][300]).all(), k
    assert np.allclose(a["mom_12"][300], c.iloc[279] / c.iloc[48] - 1)


def test_ranks_are_centred_and_outsiders_are_zero():
    r = R.ranks(np.array([[3.0, 1.0, 2.0, np.nan, 9.0]]), np.array([[True, True, True, True, False]]))
    assert np.allclose(r, [[1, -1, 0, 0, 0]])


@pytest.fixture(scope="module")
def world():
    hc = copy.deepcopy(rr.load_config(Path(CFG["panel_config"])))
    hc["grid"] |= {"first_block": 400, "step": 200, "first_test": 1800}
    hc["selection"]["block_days"][21] = 200
    rng = np.random.default_rng(3)
    n, S = 2600, 30
    X, u = rng.uniform(-1, 1, (n, S, 4)), rng.standard_normal((n, 2))
    live = np.ones((n, S), bool)
    return hc, rng, X, u, live


def fit(world, signal, u=None):
    hc, _, X, u0, live = world
    y = R.relative(signal + np.random.default_rng(5).normal(0, 1, signal.shape), live, 3.0)
    y[-21:] = np.nan
    return R.Fit(X, lambda v: u0 if u is None else u, y, live, 21, hc)


def test_pair_stage_finds_a_planted_pair_and_main_does_not(world):
    X, u = world[2], world[3]
    truth = 0.3 * X[:, :, 1] * u[:, [0]]
    f = fit(world, truth)
    main = f.stage("main", np.zeros(f.y.shape))
    pair = f.stage("pairs", main["served"])
    late = slice(1800, 2579)
    cor = lambda s: np.corrcoef(s[late].ravel(), truth[late].ravel())[0, 1]  # noqa: E731
    assert cor(pair["served"]) > 0.7 and abs(np.nan_to_num(cor(main["served"] + 1e-9 * X[:, :, 0]))) < 0.3


def test_forecasts_do_not_read_labels_that_end_in_the_block(world):
    X, u = world[2], world[3]
    f = fit(world, 0.3 * X[:, :, 1] * u[:, [0]] + 0.2 * X[:, :, 0])
    a = f.stage("pairs", f.stage("main", np.zeros(f.y.shape))["served"])["served"]
    v = 1800
    assert v in f.vs
    f.y = f.y.copy()
    f.y[v - 21:] = np.where(np.isfinite(f.y[v - 21:]), -7.0, np.nan)
    b = f.stage("pairs", f.stage("main", np.zeros(f.y.shape))["served"])["served"]
    assert np.array_equal(a[: v + 200], b[: v + 200]) and not np.array_equal(a[v + 200:], b[v + 200:])


def test_a_day_without_a_signal_holds_every_member():
    score, live = np.zeros((3, 4)), np.array([[True, True, False, True]] * 3)
    score[1] = [1, 2, 9, 3]
    w = R.weights(score, live, live, 1, "tranche", 2)
    assert np.allclose(w[0], [1 / 3, 1 / 3, 0, 1 / 3]) and np.allclose(w[1], [0, 0, 0, 1])


def test_judgement_needs_all_four_conditions():
    base = dict(rule="tranche", cost=0.0015, excess=0.01, excess_lo=-0.01, excess_last9=0.0, final_krw=9e6)
    good = base | dict(excess=0.05, excess_lo=0.01, excess_last9=0.02, final_krw=2e7)
    others = [base | {"model": k} for k in R.COMPARATORS]
    assert R.judge(pd.DataFrame([good | {"model": "CHIN"}, *others]), CFG)["passes"]
    for k, bad in {"excess_lo": -0.01, "excess": 0.0, "excess_last9": -0.01, "final_krw": 9.9e6}.items():
        assert not R.judge(pd.DataFrame([good | {"model": "CHIN", k: bad}, *others]), CFG)["passes"], k
