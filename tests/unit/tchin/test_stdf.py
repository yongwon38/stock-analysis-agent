"""STDF-Net: session labels, cutoffs, lag basis, filter, factor split and leakage (STDF-SPEC §2, §3, §5~§7, §12)."""
import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from src.tchin.hr.panel import Work
from src.tchin.stdf import explain
from src.tchin.stdf import models as M
from src.tchin.stdf import panel as P
from src.tchin.stdf import report as R
from src.tchin.stdf.data import CONFIG, Data, basis, lag_inputs, next_us, session_targets
from src.tchin.stdf.snapshot import corrected

CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
V = 1410


def make(n=1700, seed=0) -> Data:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 15))
    names = [*(f"ret_lag{k}" for k in range(5)), "ret_5d", "ret_20d", "vol_5d", "vol_20d", *(f"{g}_{w}d" for g in ("sector", "market") for w in (1, 5, 20))]
    e = rng.standard_normal((4, n))
    y = {"N": 0.3 * x[:, 0] + e[0], "D": 0.2 * x[:, 5] + e[1], "OO": 0.2 * x[:, 5] + e[3]}
    y["CC"] = y["N"] + y["D"]
    for v in y.values():
        v[-2:] = np.nan
        v[700] = np.nan
    series = {k: rng.standard_normal(n) for k in ("samsung", "sox", "kospi", "usd_krw")}
    rc = {"lookback": 120, "inner_validation_days": 250, "min_anchor_labels": 250}
    return Data(copy.deepcopy(CFG), rc, pd.DataFrame(), pd.bdate_range("2000-01-03", periods=n), pd.DataFrame(), y, {"close": x}, {"close": names}, series, V, "")


def test_session_targets_add_up_and_keep_gaps():
    o, c = np.array([10.0, 11, np.nan, 13, 14]), np.array([10.5, 11.5, 12.5, 13.5, 14.5])
    y = session_targets(o, c)
    np.testing.assert_allclose(y["N"][0] + y["D"][0], y["CC"][0])
    np.testing.assert_allclose(y["CC"][0], np.log(11.5 / 10.5))
    np.testing.assert_allclose(y["OO"][2], np.log(14 / 13))
    assert np.isnan(y["N"][1]) and np.isnan(y["OO"][[0, 1, 3, 4]]).all() and np.isfinite(y["CC"][:4]).all() and np.isnan(y["CC"][4])


def test_preopen_us_value_is_the_one_of_the_next_row():
    np.testing.assert_array_equal(next_us(np.array([1.0, 2, 3])), [2, 3, np.nan])


def test_lag_inputs_match_the_formula_with_missing_days():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((90, 2))
    x[40:44, 1] = np.nan
    for b in (basis(CFG["lag"]["bins"]), basis(half_lives=[5, 20, 60])):
        u, t = lag_inputs(x, b), 70
        w = x[t - np.arange(b.shape[1])]
        for k in range(len(b)):
            ok = np.isfinite(w)
            np.testing.assert_allclose(u[t, :, k], (b[k][:, None] * np.nan_to_num(w)).sum(0) / (np.abs(b[k])[:, None] * ok).sum(0))
    assert np.isnan(lag_inputs(x, basis([[0, 0], [1, 1]]))[41, 1]).all()


def test_smooth_penalty_is_the_second_difference_of_the_lag_curve():
    b, rng = basis(CFG["lag"]["bins"]), np.random.default_rng(1)
    sd, a = rng.uniform(0.5, 2, 13), rng.standard_normal(13)
    p = M.smooth_penalty(b, sd, 3)
    curve = [sum(a[3 + 5 * j + k] / sd[3 + 5 * j + k] * b[k] / b[k].sum() for k in range(5)) for j in range(2)]
    want = sum((np.diff(q, 2) ** 2).sum() for q in curve)
    ones = [sum((np.diff(b[k] / b[k].sum() / sd[3 + 5 * j + k], 2) ** 2).sum() for k in range(5)) for j in range(2)]
    np.testing.assert_allclose(a @ p @ a, want / (sum(ones) / 10))


def test_low_rank_solution_has_the_rank_and_a_lower_loss_than_zero():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((800, 2 + 4 * 5))
    y = x[:, 0] + (x[:, 2:].reshape(-1, 4, 5) * np.outer([1, -1, 0, 2], [1, 1, 0, 0, 0])).sum((1, 2)) + rng.standard_normal(800)
    g, c = x.T @ x / 800, x.T @ y / 800
    b = M.low_rank(g, c, 2, 5, 1, 0.01)
    assert np.linalg.matrix_rank(b[2:].reshape(4, 5), tol=1e-8) == 1
    assert ((y - x @ b) ** 2).mean() < 1.1
    full = np.linalg.solve(g + 3.0 * np.eye(22), c)
    np.testing.assert_allclose(M.low_rank(g, c, 2, 5, 4, 3.0), full, atol=1e-7)  # full rank: the ridge of L0
    assert np.abs(M.low_rank(g, 0.03 * c, 2, 5, 1, 3.0)[2:]).max() > 1e-4  # a weak signal is shrunk, not removed


@pytest.mark.parametrize("h", [1, 2])
def test_filter_without_drift_is_ridge_on_the_labels_known_that_day(h):
    rng, n, v, first, p0 = np.random.default_rng(3), 400, 300, 20, 0.004
    z, e = rng.standard_normal((n, 4)), rng.standard_normal(n)
    e[100] = np.nan
    one = np.ones(1)
    mu, var = M.filter_block(z, e, np.ones(n), h, first, v, 380, one, 0 * one, one, p0 * one)
    for o in (300, 379):
        r = np.arange(first, o - h + 1)
        r = r[np.isfinite(e[r])]
        s = np.linalg.inv(z[r].T @ z[r] + np.eye(4) / p0)
        np.testing.assert_allclose(mu[0, o], z[o] @ s @ z[r].T @ e[r], atol=1e-10)
        np.testing.assert_allclose(var[0, o], z[o] @ s @ z[o], atol=1e-10)
    assert np.isnan(mu[0, [299, 380]]).all()


def test_filter_equals_the_kalman_step_of_the_spec_with_delayed_labels():
    rng, n, h, phi, q, p0 = np.random.default_rng(4), 120, 2, 0.995, 1e-3, 0.05
    z, e = rng.standard_normal((n, 3)), rng.standard_normal(n)
    mu, var = M.filter_block(z, e, np.ones(n), h, 0, 100, n, np.array([phi]), np.array([q]), np.ones(1), np.array([p0]))
    m, c, o = np.zeros(3), p0 * np.eye(3), n - 1
    for s in range(o - h + 1):
        m, c = M.kalman_step(m, c, z[s], e[s], phi, q * np.eye(3), 1.0)
    np.testing.assert_allclose(mu[0, o], phi ** h * z[o] @ m)
    ahead = phi ** 4 * c + (phi ** 2 + 1) * q * np.eye(3)
    np.testing.assert_allclose(var[0, o], z[o] @ ahead @ z[o])


def changed(d: Data, t: int) -> Data:
    """Everything that is not known at the close of day t is replaced: inputs after t and labels that end after t."""
    q = copy.deepcopy(d)
    q.x["close"][t + 1:] += 3.0
    for s in q.series.values():
        s[t + 1:] -= 2.0
    for k, h in CFG["targets"].items():
        q.y[k][t - h + 1:] = 9.0
    return q


@pytest.mark.parametrize("t", [V, V + 130])
def test_forecasts_do_not_depend_on_anything_later(t):
    # REQ: SPEC-§9-05, STDF-SPEC-§3
    a, b = make(), changed(make(), t)

    def fit(d, k, h):
        y, x = d.y[k], d.x["close"]
        return [M.r0(d, x, y, h), M.level(d, y, h), M.fixed_lag(d, y, h).c, M.smooth_lag(d, y, h).c, M.low_rank_lag(d, y, h).c,
                *(f.c for f in M.drift(d, y, h, x, M.garch_variance(d, y, h)[2]).values())]

    for k, h in (("CC", 1), ("OO", 2)):
        for p, q in zip(fit(a, k, h), fit(b, k, h), strict=True):
            assert np.isfinite(p[..., V: t + 1]).all()
            np.testing.assert_allclose(p[..., V: t + 1], q[..., V: t + 1], rtol=0, atol=1e-9)


def test_final_choice_and_lambda_use_past_blocks_only():
    a, t = make(), V
    f = M.ridge(a, a.x["close"], a.y["CC"], 1)
    lvl = M.level(a, a.y["CC"], 1)
    y = a.y["CC"].copy()
    y[t:] = -5.0
    p, q = (M.finish(a, f, s, 1, lvl, lvl) for s in (a.y["CC"], y))
    np.testing.assert_array_equal(p.served[0, t:t + 250], q.served[0, t:t + 250])


def make_panel(d: Data, n_stocks=8, seed=5) -> P.Panel:
    rng, n = np.random.default_rng(seed), d.n
    f = rng.standard_normal(n)
    y = {k: 0.7 * f + rng.standard_normal((n_stocks, n)) for k in ("CC", "N", "D", "OO")}
    y["CC"][0] = d.y["CC"]
    rank = np.tile(np.arange(n_stocks)[:, None], (1, n)).astype(float)
    rank[:, :130] = np.inf
    raw = np.concatenate([d.x["close"][None], rng.standard_normal((n_stocks - 1, n, 15))])
    return P.Panel(["005930", "000660", *(f"{i:06d}" for i in range(1, n_stocks - 1))], raw, raw[:, :, 0].copy(), y, rank, np.zeros((n_stocks, n), bool), d.names["close"])


def test_peer_factor_leaves_the_stock_itself_out():
    p = make_panel(make())
    member = np.isfinite(p.rank)
    y = p.y["CC"].copy()
    base, which = P.factors(p, member, y, "loo")
    y[0] += 100
    moved, _ = P.factors(p, member, y, "loo")
    np.testing.assert_array_equal(base[which[0]], moved[which[0]])          # Samsung's factors do not contain Samsung
    assert not np.array_equal(base[which[1]], moved[which[1]], equal_nan=True)     # it is the peer of SK hynix
    common, w = P.factors(p, member, y, "common")
    assert (w == [0, 1]).all() and len(common) == 2


@pytest.mark.parametrize("kind", ["direct", "direct-partial", "F0", "F1"])
def test_panel_forecasts_use_no_realized_factor(kind):
    # REQ: STDF-SPEC-§6.1 (the future factor is never an input)
    d, t = make(), V + 60
    p = make_panel(d)
    d.cfg["panel"]["scale_floor"] = 0.5

    def fit(p, x):
        e = copy.deepcopy(d)
        e.x["close"] = x
        wk, y = Work(p, None, 50, d.cfg), p.y["CC"]
        fac = P.factors(p, wk.member, y, "loo")
        return P.walk(e, wk, y, 1, kind, None if kind.startswith("direct") else fac, P.factor_inputs(e, fac[0]))["c"]

    q = copy.deepcopy(p)
    q.y["CC"][:, t:] = 4.0          # labels of origin t end after the close of t
    q.raw[:, t + 1:] += 1.0
    q.ret_sd_obs[:, t + 1:] += 1.0
    x = d.x["close"].copy()
    x[t + 1:] += 1.0
    a, b = fit(p, d.x["close"]), fit(q, x)
    assert np.isfinite(a[:, :, V: t + 1]).all()
    np.testing.assert_allclose(a[:, :, V: t + 1], b[:, :, V: t + 1], rtol=0, atol=1e-5)


def test_exposure_is_the_past_ridge():
    d = make()
    p = make_panel(d)
    f, which = P.factors(p, np.isfinite(p.rank), p.y["CC"], "loo")
    h, t, i = 2, 900, 3
    beta, _ = P.exposures(p.y["CC"], f, which, h, d.cfg)
    r = np.arange(t - h - 249, t - h + 1)
    x, y = f[which[i]][:, r].T, p.y["CC"][i, r]
    ok = np.isfinite(y) & np.isfinite(x).all(1)
    g = x[ok].T @ x[ok]
    np.testing.assert_allclose(beta[i, t], np.linalg.solve(g + 0.05 * np.trace(g) / 2 * np.eye(2), x[ok].T @ y[ok]), rtol=1e-6)


def test_session_labels_survive_a_split_between_two_days():
    o, c = np.array([100.0, 51, 52]), np.array([102.0, 50, 53])  # 2:1 split overnight
    y = P.session_labels(o, c, np.array([np.log(100 / 102), np.log(53 / 50), np.nan]))
    np.testing.assert_allclose(y["D"][0], np.log(50 / 51))
    np.testing.assert_allclose(y["N"][0], np.log(100 / 102) - np.log(50 / 51), atol=1e-12)


def test_corrected_snapshot_takes_all_prices_from_one_source():
    days = pd.to_datetime(["2007-02-28", "2007-03-05"])
    raw = pd.DataFrame({"kr_005930_open": [1.0, np.nan], "kr_005930_close": [2.0, 3.0], "fx": [7.0, 8.0]}, index=days)
    nv = pd.DataFrame({"open": [1.0, 1.5, 2.5], "close": [2.0, 2.2, 3.3]}, index=pd.to_datetime(["2007-02-28", "2007-03-02", "2007-03-05"]))
    new, log = corrected(raw, {"kr_005930": nv})
    assert new["kr_005930_close"].tolist() == [2.0, 2.2, 3.3] and new["kr_005930_open"].notna().all()
    assert np.isnan(new["fx"].iloc[1]) and log["kr_005930"]["days_added"] == ["2007-03-02"]


def test_day_trade_return_and_unfilled_orders():
    net, pos = R.day_trades(np.array([0.004, 0.001, np.nan, 0.01]), np.log([1.02, 1.05, 1.0, 0.99]), 0.003, 0.001, np.zeros(4, bool))
    assert pos.tolist() == [True, False, False, True]
    np.testing.assert_allclose(net, [1.02 * 0.999 / 1.001 - 1, 0, 0, 0.99 * 0.999 / 1.001 - 1])
    assert R.fill_some(np.array([1.0, 1, 0, 0]), np.array([True, False, True, False])).tolist() == [0, 1, 1, 0]


def test_sample_crps_matches_the_definition():
    x, y = np.sort(np.random.default_rng(0).standard_normal(50)), 0.3
    want = np.abs(x - y).mean() - np.abs(x[:, None] - x).mean() / 2
    np.testing.assert_allclose(R.sample_scores(np.array([y]), [x])["crps"], want)


def test_saved_lag_and_state_coefficients_rebuild_the_forecast():
    d = make()
    d.cfg["lag"]["r0_series"] = ["samsung", "sox", "kospi"]
    y, lvl = d.y["CC"], M.level(d, d.y["CC"], 1)
    f = M.fixed_lag(d, y, 1)
    rows, moves, gap = explain.lag_rows(d, f, M.finish(d, f, y, 1, lvl, lvl))
    assert gap < 1e-12 and len(rows) and len(moves)
    np.testing.assert_allclose(moves["change_bp"], moves["formula_bp"], atol=1e-8)
    k = M.drift(d, y, 1, d.x["close"], M.garch_variance(d, y, 1)[2])["K-dlm"]
    z = M.standardize(d.x["close"], slice(119, V))
    np.testing.assert_allclose(lvl[V:V + 250] + np.einsum("tnp,np->tn", k.extra["state"][:, V:V + 250], z[V:V + 250]), k.c[:, V:V + 250], atol=1e-5)


def test_stability_of_coefficients():
    q = explain.stability("a", np.array([[1.0, 1.0], [1.0, -1.0], [2.0, -2.0]]))
    assert q["cosine_next_block"] == pytest.approx(0.5) and q["never_changed_sign"] == 0.5 and q["same_sign_share"] == pytest.approx(5 / 6)
