import numpy as np

from src.tchin.gl import compact as cp


def series(n=700, p=3, seed=0):
    return np.random.default_rng(seed).normal(0, 0.01, (n, p))


def test_a_value_is_measured_against_the_days_before_it():
    x = series(100, 1)
    z = cp.against_past(x, 60, 40)
    np.testing.assert_allclose(z[80, 0], (x[80, 0] - x[20:80, 0].mean()) / x[20:80, 0].std(ddof=1))
    assert np.isnan(z[:40]).all() and np.isfinite(z[40:]).all()


def test_nothing_of_a_day_uses_later_days():
    # REQ: SPEC-§9-05
    m, T = series(), 500
    r = m @ [0.5, -1, 0.2] + np.random.default_rng(1).normal(0, 0.01, len(m))
    m2, r2 = m.copy(), r.copy()
    m2[T + 1 :], r2[T + 1 :] = 9.0, -9.0
    a, b = cp.day_inputs(m, [[0, 1], [2]]), cp.day_inputs(m2, [[0, 1], [2]])
    for k in a:
        np.testing.assert_array_equal(a[k][: T + 1], b[k][: T + 1])
    sd, start = np.full(len(r), 0.01), np.array([0, len(r)])
    np.testing.assert_array_equal(cp.response_gap(r, m, sd, start)[: T + 1], cp.response_gap(r2, m2, sd, start)[: T + 1])


def test_the_sensitivity_does_not_see_the_return_of_its_own_day():
    m, T = series(), 500
    r = m @ [0.5, -1, 0.2]
    r2 = r.copy()
    r2[T] = 0.5
    assert cp.expected(r, m)[T] == cp.expected(r2, m)[T]


def test_expected_return_and_gap():
    m = series(3000)
    r = m @ [0.5, -1, 0.2]
    e = cp.expected(r, m, penalty=1e-9)
    np.testing.assert_allclose(e[200:], r[200:], atol=1e-6)
    late = r.copy()
    late[2000] -= 0.03                                     # 3% less than the factors suggest
    g = cp.response_gap(late, m, np.full(len(r), 0.02), np.array([0, len(r)]))
    assert g[2000, 0] > 1.3 and g[2003, 1] > 0.5 and abs(g[2003, 0]) < 0.3


def test_gap_of_a_stock_ignores_the_stock_before_it():
    m = np.vstack([series(400), series(400, seed=2)])
    r = np.random.default_rng(3).normal(0, 0.01, 800)
    q = r.copy()
    q[:400] = 0.3
    sd, start = np.full(800, 0.01), np.array([0, 400, 800])
    np.testing.assert_allclose(cp.response_gap(r, m, sd, start)[400:], cp.response_gap(q, m, sd, start)[400:], atol=1e-9)     # running sums: rounding only


def test_level_uses_the_day_before_in_the_product():
    m = series(500, 1)
    d = cp.day_inputs(m, [[0]])
    np.testing.assert_allclose(d["level_x_shock"][400], d["level"][399] * d["shock"][400])
