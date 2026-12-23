"""Task 7: forecast/calibration metrics and date-block bootstrap / HAC."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.tchin.evaluation.bootstrap import (
    block_bootstrap_ci,
    block_len_sensitivity,
    hac_mean_test,
    non_overlapping_subsample,
)
from src.tchin.evaluation.calibration import Dist, coverage, crps, nll, pit
from src.tchin.evaluation.forecast import (
    directional_accuracy,
    direction_excluded_count,
    mae,
    mcc,
    r2_oos,
    rmse,
)


def test_r2_oos_perfect_and_bench():
    rng = np.random.default_rng(0)
    y = rng.normal(size=50)
    b = np.full(50, 0.1)
    assert r2_oos(y, y, b) == pytest.approx(1.0)
    assert r2_oos(y, b, b) == pytest.approx(0.0)


def test_r2_oos_formula_and_nan():
    y = np.array([1.0, 2.0, 3.0, np.nan])
    yh = np.array([1.5, 2.0, 2.0, 5.0])
    b = np.array([2.0, 2.0, 2.0, 2.0])
    expected = 1 - (0.25 + 0 + 1) / (1 + 0 + 1)
    assert r2_oos(y, yh, b) == pytest.approx(expected)


def test_mae_rmse_and_length_mismatch():
    y = np.array([0.0, 2.0]); yh = np.array([1.0, 0.0])
    assert mae(y, yh) == pytest.approx(1.5)
    assert rmse(y, yh) == pytest.approx(np.sqrt(2.5))
    with pytest.raises(ValueError):
        mae(y, yh[:1])
    with pytest.raises(ValueError):
        r2_oos(y, yh, yh[:1])


def test_mcc_known():
    # TP=3 TN=2 FP=1 FN=2 (positive = up)
    y = np.array([1, 1, 1, 1, 1, -1, -1, -1], float)
    yh = np.array([1, 1, 1, -1, -1, 1, -1, -1], float)
    tp, tn, fp, fn = 3, 2, 1, 2
    exp = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    assert mcc(y, yh) == pytest.approx(exp)
    assert directional_accuracy(y, yh) == pytest.approx(5 / 8)


def test_mcc_undefined_is_zero_and_zero_exclusion():
    y = np.array([1.0, 2.0, 3.0]); yh = np.array([1.0, 1.0, 1.0])
    assert mcc(y, yh) == 0.0  # no negative predictions -> zero denominator
    y = np.array([0.0, 1.0, -1.0, 1.0, np.nan])
    yh = np.array([1.0, 0.0, -1.0, 1.0, 1.0])
    assert directional_accuracy(y, yh) == pytest.approx(1.0)  # only last valid pairs 3,4
    assert direction_excluded_count(y, yh) == 2  # NaN pair not counted as excluded-for-zero


def test_normal_nll_matches_scipy():
    y = np.array([0.1, -0.4, 1.2]); loc = np.array([0.0, 0.1, 1.0]); sc = np.array([1.0, 0.5, 2.0])
    d = Dist("normal", loc, sc)
    assert nll(y, d) == pytest.approx(-stats.norm.logpdf(y, loc, sc).mean())


def test_t_nll_matches_scipy_and_vectorized_df():
    y = np.array([0.1, -0.4, 1.2]); df = np.array([3.0, 5.0, 1.5])
    d = Dist("t", np.zeros(3), np.array([1.0, 0.5, 2.0]), df)
    assert nll(y, d) == pytest.approx(-stats.t.logpdf(y, df, 0, np.array([1.0, 0.5, 2.0])).mean())


def test_normal_crps_closed_form_known():
    # CRPS(N(0,1), 0) = 2*phi(0) - 1/sqrt(pi)
    d = Dist("normal", np.array([0.0]), np.array([1.0]))
    assert crps(np.array([0.0]), d) == pytest.approx(2 * stats.norm.pdf(0) - 1 / np.sqrt(np.pi))


def test_t_crps_against_sampling():
    rng = np.random.default_rng(1)
    for df in (3.0, 6.0):
        loc, sc, y = 0.2, 1.3, 0.9
        x = stats.t.rvs(df, loc, sc, size=2_000_000, random_state=rng)
        x2 = stats.t.rvs(df, loc, sc, size=2_000_000, random_state=rng)
        mc = np.abs(x - y).mean() - 0.5 * np.abs(x - x2).mean()
        got = crps(np.array([y]), Dist("t", np.array([loc]), np.array([sc]), np.array([df])))
        assert abs(got - mc) < 1e-2


def test_t_crps_large_df_approaches_normal():
    y = np.array([0.7])
    t = crps(y, Dist("t", np.array([0.0]), np.array([1.0]), np.array([1e6])))
    n = crps(y, Dist("normal", np.array([0.0]), np.array([1.0])))
    assert t == pytest.approx(n, abs=1e-4)


def test_t_crps_df_le_1_raises():
    with pytest.raises(ValueError):
        crps(np.array([0.0]), Dist("t", np.array([0.0]), np.array([1.0]), np.array([1.0])))


def test_dist_validation():
    with pytest.raises(ValueError):
        Dist("t", np.zeros(2), np.ones(2), None)
    with pytest.raises(ValueError):
        Dist("t", np.zeros(2), np.ones(2), np.array([0.0, 3.0]))
    with pytest.raises(ValueError):
        Dist("normal", np.zeros(2), np.array([1.0, -1.0]))
    with pytest.raises(ValueError):
        Dist("cauchy", np.zeros(2), np.ones(2))
    t = Dist("t", np.zeros(2), np.ones(2), np.array([1.5, 2.0]))  # df<=2 allowed
    assert t.df is not None


def test_coverage_calibrated_normal():
    rng = np.random.default_rng(2)
    y = rng.normal(size=100_000)
    d = Dist("normal", np.zeros_like(y), np.ones_like(y))
    cov = coverage(y, d)
    assert set(cov) == {0.5, 0.8, 0.9, 0.95}
    for lv, c in cov.items():
        assert c == pytest.approx(lv, abs=0.005)


def test_pit_uniform():
    rng = np.random.default_rng(3)
    y = stats.t.rvs(4, size=20_000, random_state=rng)
    u = pit(y, Dist("t", np.zeros_like(y), np.ones_like(y), np.full_like(y, 4.0)))
    assert stats.kstest(u, "uniform").pvalue > 0.01
    assert u.min() >= 0 and u.max() <= 1


def test_block_bootstrap_ci_contains_mean_and_deterministic():
    rng = np.random.default_rng(4)
    x = rng.normal(0.3, 1.0, size=500)
    lo, hi = block_bootstrap_ci(x, block_len=20, seed=7)
    assert lo < x.mean() < hi
    assert (lo, hi) == block_bootstrap_ci(x, block_len=20, seed=7)
    assert (lo, hi) != block_bootstrap_ci(x, block_len=20, seed=8)


def test_block_bootstrap_wider_for_autocorrelated():
    rng = np.random.default_rng(5)
    e = rng.normal(size=2000)
    ar = np.zeros(2000)
    for t in range(1, 2000):
        ar[t] = 0.9 * ar[t - 1] + e[t]
    w1 = np.subtract(*block_bootstrap_ci(ar, 1, seed=0)[::-1])
    w60 = np.subtract(*block_bootstrap_ci(ar, 60, seed=0)[::-1])
    assert w60 > 1.5 * w1


def test_block_len_sensitivity_keys():
    x = np.random.default_rng(6).normal(size=300)
    out = block_len_sensitivity(x, lens=(5, 20, 60, 120))
    assert set(out) == {5, 20, 60, 120}
    assert all(len(v) == 2 and v[0] < v[1] for v in out.values())


def test_non_overlapping_step_equals_h():
    idx = pd.date_range("2020-01-01", periods=23, freq="B")
    sub = non_overlapping_subsample(idx, 5)
    assert list(sub) == list(idx[::5])
    assert non_overlapping_subsample(np.arange(10), 3).tolist() == [0, 3, 6, 9]
    with pytest.raises(ValueError):
        non_overlapping_subsample(idx, 0)


def test_hac_matches_statsmodels_newey_west():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(8)
    e = rng.normal(size=400)
    d = np.zeros(400)
    for t in range(1, 400):
        d[t] = 0.5 * d[t - 1] + e[t]
    d += 0.1
    for lag in (0, 4, 10):
        res = sm.OLS(d, np.ones(400)).fit(cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": False})
        out = hac_mean_test(d, lag=lag)
        assert out["mean"] == pytest.approx(d.mean())
        assert out["hac_se"] == pytest.approx(res.bse[0], rel=1e-9)
        assert out["t_stat"] == pytest.approx(res.tvalues[0], rel=1e-9)
        assert out["p_value"] == pytest.approx(2 * stats.norm.sf(abs(res.tvalues[0])), rel=1e-9)
        assert out["lag"] == lag


def test_hac_default_lag_uses_horizon():
    d = np.random.default_rng(9).normal(size=400)
    base = int(np.floor(4 * (400 / 100) ** (2 / 9)))
    assert hac_mean_test(d)["lag"] == base
    assert hac_mean_test(d, h=120)["lag"] == 119
    assert hac_mean_test(d, h=1)["lag"] == base


def test_hac_hand_computed_small():
    d = np.array([1.0, 2.0, 3.0, 4.0])  # mean 2.5, dev -1.5 -.5 .5 1.5
    g0 = (2.25 + 0.25 + 0.25 + 2.25) / 4
    g1 = (0.75 - 0.25 + 0.75) / 4
    lrv = g0 + 2 * (1 - 1 / 2) * g1
    out = hac_mean_test(d, lag=1)
    assert out["hac_se"] == pytest.approx(np.sqrt(lrv / 4))


def test_nan_ignored_in_bootstrap_and_hac():
    x = np.array([1.0, np.nan, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert hac_mean_test(x, lag=1)["mean"] == pytest.approx(np.nanmean(x))
    lo, hi = block_bootstrap_ci(x, 2, n_boot=200)
    assert np.isfinite(lo) and np.isfinite(hi)


def test_direction_metrics_known():
    # REQ: PAPER-§7.2-05
    from src.tchin.evaluation.forecast import direction_metrics

    y = np.array([1.0, 1.0, 1.0, -1.0, -1.0, 0.0])
    yh = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0])  # last pair excluded (flat outcome)
    d = direction_metrics(y, yh, h=1)
    assert d["dir_n"] == 5
    assert d["dir_hit_rate"] == pytest.approx(3 / 5) == directional_accuracy(y, yh)
    assert d["dir_always_up_rate"] == pytest.approx(3 / 5)
    assert d["dir_hit_edge"] == pytest.approx(0.0)
    assert d["dir_hit_rate_when_up"] == pytest.approx(2 / 3)
    assert d["dir_hit_rate_when_down"] == pytest.approx(1 / 2)
    assert d["dir_balanced_accuracy"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    assert d["dir_precision_up"] == pytest.approx(2 / 3)
    assert d["dir_precision_down"] == pytest.approx(1 / 2)


def test_direction_metrics_constant_up_and_no_direction():
    from src.tchin.evaluation.forecast import direction_metrics

    y = np.where(np.arange(100) % 3 == 0, -1.0, 1.0)
    up = direction_metrics(y, np.ones(100), h=5)
    assert (up["dir_hit_edge"], up["dir_hit_edge_ci_lo"], up["dir_hit_edge_ci_hi"]) == (0.0, 0.0, 0.0)
    assert up["dir_balanced_accuracy"] == 0.5
    none = direction_metrics(y, np.zeros(100), h=5)
    assert none["dir_n"] == 0 and np.isnan(none["dir_hit_rate"])
