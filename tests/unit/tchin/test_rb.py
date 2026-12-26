"""RB-HR-CHIN: features and products use the past only, priors match their closed forms, lambda 0 is the lower stage."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.tchin.rb import bank as B
from src.tchin.rb import bayes, pairs
from src.tchin.rb.evaluate import holm
from src.tchin.rb.transfer import posterior_from_sources

CFG = yaml.safe_load(Path("configs/rb_hr_chin.yaml").read_text(encoding="utf-8"))
NAMES = ("samsung", "samsung_volume", "hynix", "hynix_volume", "kospi", "sox", "sp500", "nasdaq100", "vix", "vix_level", "nvda", "mu", "usd_krw", "wti", "gold", "peer")
STARTS = [700, 950]


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(1)
    s = {k: rng.standard_normal(1100) * 0.02 for k in NAMES}
    s["vix_level"] = 20 * np.exp(np.cumsum(s["vix"]) * 0.2)
    s["nvda"][rng.integers(0, 1100, 40)] = np.nan
    return s


def test_later_values_never_change_earlier_rows(series):
    # REQ: RB-SPEC-§10.3 (future mutation invariance), SPEC-§9-05
    a = B.build(series, CFG, STARTS)
    for t in (800, 960):
        moved = {k: np.where(np.arange(1100) > t, v * 3 + 1, v) for k, v in series.items()}
        b = B.build(moved, CFG, STARTS)
        for f in a.x:
            np.testing.assert_allclose(a.x[f][: t + 1], b.x[f][: t + 1], atol=1e-12, err_msg=f)
        for k in a.prim:
            np.testing.assert_allclose(a.prim[k][: t + 1], b.prim[k][: t + 1], atol=1e-12, err_msg=k)
        for kind in ("lag", "static", "window"):
            p, q = (pairs.Dictionary(x.prim, CFG["pairs"], kind).design(700) for x in (a, b))
            np.testing.assert_allclose(p[: t + 1], q[: t + 1], atol=1e-10)


def test_relative_return_and_past_exposure(series):
    b, s, t = B.build(series, CFG, STARTS), series, 500
    j = b.names["A"].index("rel_ss_skh_5d")
    assert b.x["A"][t, j] == pytest.approx((s["samsung"] - s["hynix"])[t - 4: t + 1].sum())
    x, y = s["kospi"][t - 120: t], s["samsung"][t - 120: t]  # the exposure of the one-day shock ends the day before
    k = np.cov(x, y, bias=True)[0, 1] / (x.var() * 1.05)
    a0, b0 = B.beta(s["samsung"], s["kospi"], CFG["bank"]["beta"], 1)
    assert b0[t] == pytest.approx(k) and a0[t] == pytest.approx(y.mean() - k * x.mean())


def test_missing_us_day_is_missing_not_zero(series):
    b = B.build(series, CFG, STARTS)
    gone = np.flatnonzero(np.isnan(series["nvda"]))
    gone = gone[gone > 300]
    assert np.isnan(b.x["D"][gone, b.names["D"].index("shock_nvda")]).all()
    dc = pairs.Dictionary(b.prim, CFG["pairs"])
    x = dc.design(700)
    assert np.isnan(x[gone, dc.names.index("nvda[l0]*usd_krw[l0]")]).all() and (x[gone, -1] > 0).all()


def test_lag_dyads_of_the_spec():
    x = np.arange(12.0).reshape(6, 2)
    x[3, 1] = np.nan
    got = pairs.lag_dyads(x, np.array([[0, 1, 1, 0], [0, 1, 0, 2]]))
    assert np.isnan(got[0, 0]) and np.isnan(got[:2, 1]).all() and np.isnan(got[3, 0]) and np.isnan(got[5, 1])
    assert got[2, 0] == x[1, 0] * x[2, 1] and got[4, 1] == x[4, 0] * x[2, 1]
    assert pairs.lag_dyads(x[:0], np.array([[0, 1, 0, 0]])).shape == (0, 1)
    with pytest.raises(ValueError):
        pairs.lag_dyads(x, np.array([[0, 1, -1, 0]]))


def test_dictionary_size_and_smoothness_only_between_lags(series):
    dc = pairs.Dictionary(B.build(series, CFG, STARTS).prim, CFG["pairs"])
    assert len(dc.pairs) <= 20 and 40 <= len(dc.names) - 1 <= 80 and len(set(dc.names)) == len(dc.names)
    typed = [i for i, r in enumerate(dc.rows) if r[1] == "x" or r[1][0] == "w"]
    assert not dc.diff[:, typed].any() and not dc.diff[:, -1].any()
    for r in dc.diff:
        i, j = np.flatnonzero(r)
        assert dc.group[i] == dc.group[j]
        (_, a, _, b), (_, p, _, q) = dc.rows[i], dc.rows[j]
        assert (a == p) != (b == q)  # one lag moves, the other stays


def test_isotropic_posterior_is_ridge_and_a_large_kappa_joins_neighbours():
    # REQ: RB-SPEC-§5.1, RB-SPEC-§10.3
    rng = np.random.default_rng(0)
    z, e, n = rng.standard_normal((300, 6)), rng.standard_normal(300), 300
    m, c = bayes.gaussian_posterior(z, e, np.full(n, 2.0), np.zeros(6), np.eye(6) * 0.5 * n / 2.0)
    np.testing.assert_allclose(m, np.linalg.solve(z.T @ z + 0.5 * n * np.eye(6), z.T @ e), atol=1e-12)
    assert np.linalg.eigvalsh(c).min() > 0
    D = np.zeros((1, 6))
    D[0, :2] = -1, 1
    far = bayes.gaussian_posterior(z, e, np.ones(n), np.zeros(6), 10 * bayes.shape(D, 1e6))[0]
    assert abs(far[0] - far[1]) < 1e-4


def test_marginal_likelihood_against_the_dense_formula():
    rng = np.random.default_rng(2)
    z, e, group = rng.standard_normal((40, 5)), rng.standard_normal(40), np.array([0, 0, 1, 1, 2])
    D = np.zeros((1, 5))
    D[0, :2] = -1, 1
    k0, th = bayes.shape(D, 1.0), np.log(np.array([[0.3, 0.1, 0.2, 0.9], [0.05, 0.4, 0.1, 1.1]]))
    got, _ = bayes.log_posterior(th, z.T @ z, z.T @ e, e @ e, 40, group, k0, 0.2)
    dense = []
    for q in np.exp(th):
        s = np.diag(q[group])
        cov = q[-1] ** 2 * np.eye(40) + z @ s @ np.linalg.inv(k0) @ s @ z.T
        dense.append(-0.5 * np.linalg.slogdet(cov)[1] - 0.5 * e @ np.linalg.solve(cov, e) + (-0.5 * q[:-1] ** 2 / 0.04 + np.log(q[:-1])).sum())
    assert got[0] - got[1] == pytest.approx(dense[0] - dense[1])


def test_hierarchy_keeps_a_strong_pair_shrinks_the_rest_and_mixes():
    rng = np.random.default_rng(3)
    z, group = rng.standard_normal((3000, 9)), np.repeat([0, 1, 2], 3)
    e = 0.15 * z[:, 0] + rng.standard_normal(3000)
    r = bayes.hierarchical(z, e, group, np.eye(9), CFG["bayes"]["hier"], 0)
    assert r["mean"][0] > 0.08 and np.abs(r["mean"][3:]).max() < 0.03 and r["mean_positive"][0] > 0.99 and r["tau"][0] > r["tau"][1:].max()
    assert r["rhat"] < 1.1


def test_transfer_limits():
    # REQ: RB-SPEC-§5.3
    rng = np.random.default_rng(4)
    a, b = rng.standard_normal((200, 4)), rng.standard_normal((5000, 4))
    w = np.array([0.2, -0.1, 0.0, 0.1])
    g0, c0, g1, c1 = a.T @ a, a.T @ (a @ w), b.T @ b, b.T @ (b @ w)
    source = np.linalg.solve(g1 + 5000 * 0.01 * np.eye(4), c1)
    np.testing.assert_allclose(posterior_from_sources(g0 * 0, c0 * 0, g1, c1, 5000, 0.01, 0.1, 2.0), source, atol=1e-10)  # no own data: the source
    np.testing.assert_allclose(posterior_from_sources(g0, c0, g1, c1, 5000, 0.01, 1e9, 2.0), w, atol=1e-6)  # no trust in the sources: own data
    assert np.linalg.norm(posterior_from_sources(g0, c0, g1, c1, 5000, 0.01, 0.1, 2.0, centered=False)) < np.linalg.norm(w)


def test_holm():
    np.testing.assert_allclose(holm(np.array([0.04, 0.01, 0.03, 0.5])), [0.09, 0.04, 0.09, 0.5])


@pytest.fixture(scope="module")
def real():
    if not Path("data/clean/s0_v5/dataset.parquet").exists():
        pytest.skip("the snapshot is not on this machine")
    from src.tchin.rb import stages as S

    d = S.load()
    return S, d, S.Kit(d)


def test_stage_reads_known_labels_only_and_lambda_zero_is_the_base(real):
    S, d, kit = real
    y, v = d.y["CC"], d.starts[-3]
    base = np.where(np.arange(d.n) >= 1160, 0.0, np.nan)[None]
    changed = np.where(np.arange(d.n) >= v, 5.0, y)
    a, b = (S.product_ridge(kit, q[None], 1, base) for q in (y, changed))
    np.testing.assert_array_equal(a.D[:, :, : v + 250], b.D[:, :, : v + 250])  # the block that starts on day v included
    assert np.abs(b.D[:, :, v + 250:] - a.D[:, :, v + 250:]).max() > 0
    nothing = S.Fit(a.D * 0, a.settings, a.default)
    np.testing.assert_array_equal(S.finish(d, "x", y[None], 1, base, np.zeros((1, d.n)), nothing).served, base)


def test_family_choice_ignores_unknown_losses(real):
    S, d, _ = real
    y, v = d.y["CC"], d.starts[-3]
    zero = np.where(np.arange(d.n) >= 1160, 0.0, np.nan)
    late = np.where(np.arange(d.n) >= v, np.nan_to_num(y), zero)  # perfect, but only from day v on
    good = np.where(np.isfinite(zero), 0.2 * np.nan_to_num(y), np.nan)
    got = S.accept(d, y, 1, zero, zero, {"A": late, "B": good}, 1.0)
    assert "A" not in got[v] and "B" in got[v]


def test_locked_period_is_not_loaded(real):
    assert str(real[1].dates[-1].date()) == "2024-12-18"


def test_short_list_has_one_group_per_product_and_uses_the_past_only(series):
    from src.tchin.rb.small import CONFIG, dictionary

    own = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["products"]
    a = dictionary(B.build(series, CFG, STARTS).prim, own)
    assert 5 <= len(a.names) - 1 <= 10 and len(set(a.group)) == len(a.names) and a.diff.shape == (0, len(a.names))
    np.testing.assert_array_equal(bayes.shape(a.diff, 1.0), np.eye(len(a.names)))
    moved = {k: np.where(np.arange(1100) > 800, v * 3 + 1, v) for k, v in series.items()}
    b = dictionary(B.build(moved, CFG, STARTS).prim, own)
    np.testing.assert_allclose(a.design(700)[:801], b.design(700)[:801], atol=1e-10)


def test_sign_test_ignores_shared_size_and_finds_a_planted_mean():
    from src.tchin.rb.diagnose import clipped, sign_test

    rng = np.random.default_rng(3)
    size = np.exp(rng.standard_normal(3000))                     # days on which inputs and errors are large together
    x, e = rng.standard_normal((3000, 10)) * size[:, None], rng.standard_normal(3000) * size
    assert sign_test(e, x, rng, 400)["p"] > 0.05
    assert sign_test(e + 0.5 * x[:, 0], x, rng, 400)["p"] < 0.01
    late = np.where(np.arange(3000)[:, None] >= 2000, x * 100, x)  # limits come from the training rows only
    np.testing.assert_array_equal(clipped(x, np.arange(2000))[:2000], clipped(late, np.arange(2000))[:2000])
    assert np.abs(clipped(late, np.arange(2000))).max() <= np.abs(x[:2000]).max()
