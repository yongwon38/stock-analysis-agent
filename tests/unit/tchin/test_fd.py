"""Market/stock parts, R0 of each stock, and the shrinkage of the pooled residual model."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.tchin.gl import check_r0, fd, run_fd
from src.tchin.gl.run import label_masks

RC = {"lookback": 20, "inner_validation_days": 250, "min_anchor_labels": 250}


def test_forward_sum_uses_the_next_days_only():
    r = np.array([9.0, 1, 2, 3, np.nan, 5, 6])
    out = fd.forward_sum(r, [1, 2])
    np.testing.assert_allclose(out[:3, 0], [1, 2, 3])
    np.testing.assert_allclose(out[:2, 1], [3, 5])
    assert np.isnan(out[3, 0]) and np.isnan(out[2, 1]) and np.isnan(out[-1]).all()


def test_the_parts_add_up_to_the_return():
    # REQ: SPEC-§9-09
    rng = np.random.default_rng(0)
    y, mean, ym, mm = rng.normal(size=(4, 50, 3))
    beta = rng.normal(1, 0.3, 50)
    u = fd.split(y, mean, beta, ym, mm)
    np.testing.assert_allclose(fd.join(mean, beta, ym - mm, u), y, atol=1e-12)
    np.testing.assert_array_equal(fd.join(mean, beta, 0 * ym, 0 * u), mean)


def data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.02, n)
    x = fd.r0_inputs(r, {"index_sox_close__ret": rng.normal(0, 0.02, n), "index_kospi_close__ret": rng.normal(0, 0.01, n)})
    return x, fd.forward_sum(r, [1, 5])


def test_r0_of_a_stock_does_not_use_the_future():
    # REQ: SPEC-§9-05, SPEC-§8.1-02
    x, y = data()
    grid = fd.r0_grid(1500, 1250, 3, 250, RC)
    a = fd.each_r0(grid, [x], [y], [1, 5], workers=1)[0]
    assert np.isfinite(a[1250:]).all() and np.isnan(a[:1000]).all()     # the first forecast block starts after 500 days of its own warm blocks
    T, rng = 1320, np.random.default_rng(1)
    x2, y2 = x.copy(), y.copy()
    x2[T + 1 :] = rng.normal(size=x2[T + 1 :].shape)
    for j, h in enumerate((1, 5)):
        y2[T + 1 - h :, j] = rng.normal(size=len(y2) - T - 1 + h)
    b = fd.each_r0(grid, [x2], [y2], [1, 5], workers=1)[0]
    np.testing.assert_array_equal(a[: T + 1], b[: T + 1])


def test_a_stock_with_a_short_past_has_no_r0():
    x, y = data()
    y[:1100] = np.nan
    assert np.isnan(fd.each_r0(fd.r0_grid(1500, 1250, 3, 250, RC), [x], [y], [1, 5], workers=1)[0]).all()


def test_kospi_ridge_can_choose_the_past_mean_and_ignores_later_labels():
    rng = np.random.default_rng(2)
    x, n = rng.normal(size=(1200, 6)), 1200
    z = 0.5 * x[:, 0] + rng.normal(size=n)
    masks, new = label_masks(n, 900, 250, [1]), np.arange(900, 1150)
    f, a = fd.market_ridge(x, z, masks, 0, new, [0.01, 1.0])
    assert np.isfinite(a) and np.corrcoef(f, x[new, 0])[0, 1] > 0.9
    z2, x2 = z.copy(), x.copy()
    z2[899:], x2[1000:] = 7, 9
    g, _ = fd.market_ridge(x2, z2, masks, 0, new, [0.01, 1.0])
    np.testing.assert_array_equal(f[:100], g[:100])
    f, a = fd.market_ridge(x, np.where(np.arange(n) < 650, x[:, 0], -x[:, 0]), masks, 0, new, [0.01])   # the relation turns around
    assert np.isinf(a) and not f.any()


def test_common_alpha():
    rng = np.random.default_rng(3)
    day = np.repeat(np.arange(400), 5)
    g = rng.normal(size=2000)
    assert fd.common_alpha(0.5 * g, g, day, 1) == pytest.approx(0.5, rel=0.01)
    assert fd.common_alpha(-g, g, day, 1) == 0 and fd.common_alpha(3 * g, g, day, 1) == 1
    assert fd.common_alpha(g[:0], g[:0], day[:0], 1) == 0
    assert fd.common_alpha(0.5 * g, g, day, 20) < fd.common_alpha(0.5 * g, g, day, 1)


def test_stock_alphas_go_back_to_the_common_one():
    rng = np.random.default_rng(4)
    stock = np.repeat(np.arange(30), 600)
    g = rng.normal(size=len(stock))
    true = np.r_[np.full(15, 0.2), np.full(15, 0.8)]
    every = np.ones(30, bool)
    a, v = fd.stock_alphas(true[stock] * g + 0.5 * rng.normal(size=len(g)), g, stock, 1, 0.5, 31, 120, np.r_[every, False])
    assert v > 0 and np.abs(a[:30] - true).max() < 0.1 and a[30] == 0.5   # the last stock has no history
    a, v = fd.stock_alphas(0.5 * g + 5 * rng.normal(size=len(g)), g, stock, 1, 0.5, 30, 120, every)
    assert np.abs(a - 0.5).max() < 0.15 and (a >= 0).all() and (a <= 1).all()


class Fake(SimpleNamespace):
    pass


def setup():
    """Two training stocks and the target over 1000 days; windows of 250 days from day 250."""
    day = np.tile(np.arange(1000), 3)
    stock = np.repeat([0, 1, 2], 1000)
    order = np.argsort(day, kind="stable")
    store = Fake(stock=stock[order], day=day[order], symbols=["a", "b", "005930"], target=2)
    return Fake(d=Fake(store=store, dates=range(1000)), day=day[order], member=stock[order] != 2, inp=Fake(row=np.arange(3000)),
                base={"window": {"first_test": 500, "step": 250}}, rule={"residual": {"p6_min_days": 120}})


def parts_of(u, g):
    out = {}
    for k in (-1, 0, 1):
        at = np.flatnonzero((u.day >= 500 + 250 * k) & (u.day < 750 + 250 * k))
        out[k] = {"at": at, "C": g[at]}
    return out


@pytest.mark.parametrize("by_stock", [False, True])
def test_alpha_reads_only_ended_labels_of_earlier_windows(by_stock):
    # REQ: SPEC-§8.1-02
    u, rng = setup(), np.random.default_rng(5)
    g = rng.normal(size=(3000, 1))
    e = 0.4 * g + rng.normal(size=(3000, 1))
    a, _ = run_fd.shrink(u, parts_of(u, g), e, [5], "C", by_stock)
    e2 = e.copy()
    e2[u.day >= 500 - 5] = 99                                   # labels of the days from 495 on end inside window 0
    b, _ = run_fd.shrink(u, parts_of(u, g), e2, [5], "C", by_stock)
    np.testing.assert_array_equal(a[0], b[0])
    assert not np.allclose(a[1], b[1])


def test_the_common_alpha_never_sees_the_target_stock():
    u, rng = setup(), np.random.default_rng(6)
    g = rng.normal(size=(3000, 1))
    e = 0.4 * g + rng.normal(size=(3000, 1))
    e2 = e.copy()
    e2[~u.member] = 50
    a, b = (run_fd.shrink(u, parts_of(u, g), q, [5], "C")[1] for q in (e, e2))
    assert a == b


def test_no_alpha_means_r0():
    u, rng = setup(), np.random.default_rng(7)
    g = rng.normal(size=(3000, 1))
    f, log = run_fd.shrink(u, parts_of(u, g), -g, [1], "C")
    assert log["0/0"]["alpha"] == 0 and not f[0].any() and not f[1].any()


def test_residual_labels_exist_only_after_forecasts_exist():
    u = Fake(day=np.array([1158, 1159, 2000]), inp=Fake(row=np.arange(3)), base={"window": {"first_test": 1909, "step": 250}})
    z = np.array([[1.0], [2.0], [9.0]])
    np.testing.assert_array_equal(run_fd.residual_label(u, z, np.full((3, 1), 0.5)), [[np.nan], [1.5], [5.0]])


def table(**over):
    row = {"model": "B", "against": "R0", "h": 1, "gain": 0.01, "lo": 0.001, "hi": 0.02, "first8": 0.01, "last9": 0.01}
    return pd.DataFrame([row | over, row | {"against": "past_mean"}])


def test_judgement():
    assert run_fd.stocks_pass(table(), "B") == [1]
    for bad in ({"lo": -0.001}, {"first8": -0.1}, {"last9": -0.1}):
        assert run_fd.stocks_pass(table(**bad), "B") == []
    t = table(against="B_plain", lo=-1)
    assert run_fd.chin_starts(t, ("B",)) == ["B < B_plain h1"] and run_fd.chin_starts(t, ("A",)) == []


def test_the_plain_money_loop():
    o, c = np.array([10.0, 10, 20, 20]), np.array([10.0, 20, 20, 30])
    assert check_r0.money(np.array([0.01, -0.01, 0, 0]), o, c, 100, cost=0) == pytest.approx(200)
    assert check_r0.money(np.array([0.0, 0, 0, 0]), o, c, 100) == 100
    assert check_r0.money(np.array([0.01, 0, 0, 0]), np.array([10, np.nan, 20, 20]), c, 100, cost=0) == pytest.approx(150)


def chin_design():
    from src.tchin.gl import fd_chin

    c = {"own_blocks": {"returns": ["ret20"], "volatility": ["vol20"]},
         "series_blocks": {"move": [1, 5], "sensitivity_in_products": [[60, 0]], "state": {"vol20": -3.65, "ret20": 0.0}}}
    name = ["ret20", "vol20", "fx_move1", "fx_move5", "fx_corr60_lag0", "fx_beta60_lag0", "fx_corr60_lag0_x_move1", "vix_move1", "vix_move5"]
    x = np.array([[1.0, -3.65, 2, 3, 0.5, 9, 7, 1, 1], [1.0, -3.65, 2, 3, -0.5, 9, 7, 1, 1]])
    return fd_chin.design(name, x, ["fx"], ["vix"], c)


def test_chin_blocks_and_products():
    x, group, blocks = chin_design()
    assert blocks == ["own returns", "own volatility", "fx move", "fx sensitivity", "fx sensitivity x move", "fx state x move", "fx state x sensitivity x move", "vix move"]
    assert np.bincount(group).tolist() == [1, 1, 2, 2, 2, 4, 4, 2]
    np.testing.assert_allclose(x[0, group == 4], [1.0, 1.5])
    np.testing.assert_allclose(x[0, group == 5], [0, 0, 2, 3], atol=1e-6)
    np.testing.assert_allclose(x[0, group == 6], [0, 0, 1.0, 1.5], atol=1e-6)


def test_the_same_macro_move_gives_two_stocks_with_other_sensitivity_other_forecasts():
    x, group, _ = chin_design()
    b = (group == 4) * 1.0
    f = x @ b
    assert f[0] == -f[1] != 0                                   # sensitivity +0.5 and -0.5
    assert np.ptp(x @ ((group == 2) * 1.0)) == 0                # the move alone treats all stocks alike


def test_score_variance_of_independent_days():
    import torch

    from src.tchin.gl import fd_chin

    rng, n = np.random.default_rng(8), 3000
    day = torch.as_tensor(np.repeat(np.arange(n), 4))
    z, y = (torch.as_tensor(rng.normal(size=s), dtype=torch.float32) for s in ((4 * n, 2), 4 * n))
    v = fd_chin.noise(z, y, torch.full((4 * n,), 1 / (4 * n)), day, torch.ones(n, dtype=torch.float64), 1)
    np.testing.assert_allclose(v.numpy(), 0.25, rtol=0.15)      # mean of 4 independent products of variance 1
