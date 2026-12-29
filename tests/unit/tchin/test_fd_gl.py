"""FD-GL-CHIN (configs/fd_gl_chin.yaml)."""
# REQ: SPEC-§9-05, PAPER-§8.2-05
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.tchin.gl import chin40 as ch
from src.tchin.gl import fd
from src.tchin.gl import fd_gl as fg
from src.tchin.gl import run as g1
from src.tchin.gl import run_derived as rd
from src.tchin.gl import run_fd_gl as rg

RULE = rd.read(rg.CONFIG)
CPU = torch.device("cpu")


# ------------------------------------------------------------------ rules


def test_config_keeps_the_specification():
    assert RULE["horizons"] == [1, 5, 20] and str(RULE["last_day"]) == "2024-12-18" and RULE["seed"] == 0
    g = {k: v for k, v in RULE["partial_pooling"]["groups"].items() if isinstance(v, list)}
    names = [n for v in g.values() for n in v]
    assert len(g) == 4 and len(names) == 24 == len(set(names))
    assert sum(RULE["judgement"]["families"].values()) == 12 + 15 + 18
    assert RULE["partial_pooling"]["variance_over_noise"][0] == 0.0


def test_lambda_is_the_formula_of_the_specification():
    y, f = np.array([1.0, -2.0, 3.0, np.nan]), np.array([2.0, -1.0, 4.0, 5.0])
    assert fg.shrink(y, f) == pytest.approx((2 + 2 + 12) / (4 + 1 + 16))
    assert fg.shrink(y, -f) == 0.0 and fg.shrink(10 * y, f) == 1.0
    assert fg.shrink(np.zeros(0), np.zeros(0)) == 0.0 and fg.shrink(y, 0 * f) == 0.0


def test_the_steady_choice_prefers_strong_penalties_and_needs_a_real_gain_for_the_past_mean():
    order = fg.strength_order(3, 2)                     # l1 weak -> strong, fraction 1.0 (no pair) first
    assert order.tolist() == [4, 2, 0, 5, 3, 1]
    assert fg.steady([], 1, order) == (4, False)
    g = np.random.default_rng(0)
    base = g.chisquare(3, (500, 1))
    noise = 0.2 * g.standard_normal((500, 7))
    same = base + noise - noise.mean(0)                 # equal mean errors
    assert fg.steady([same], 1, order)[0] == 4                                       # the strongest of equal ones
    better = same.copy()
    better[:, 1 + 3] -= 0.5
    assert fg.steady([better[:250], better[250:]], 1, order) == (3, False)
    better[:, 0] -= 1.0
    assert fg.steady([better], 1, order) == (3, True)


def test_market_curve_repeats_the_ridge_of_the_earlier_model():
    g = np.random.default_rng(1)
    x, n = g.standard_normal((900, 6)), 900
    z = 0.3 * x[:, 0] + g.standard_normal(n)
    masks, new, alphas = g1.label_masks(n, 700, 250, [5]), np.arange(700, 900), [0.1, 1.0, 10.0]
    c, f = fg.market_curve(x, z, masks, 0, new, alphas)
    i, zero = rg.market_choice(c, alphas)
    old, a = fd.market_ridge(x, z, masks, 0, new, alphas)
    assert not zero and a == alphas[i]
    np.testing.assert_allclose(f[:, i], old, atol=1e-12)
    late = z.copy()
    late[695:] = 99.0                                   # labels that end on day 700 or later
    np.testing.assert_allclose(fg.market_curve(x, late, masks, 0, new, alphas)[1], f, atol=1e-12)


# ------------------------------------------------------------------ parts of the return


def test_parts_give_the_return_back_and_ignore_later_days():
    g = np.random.default_rng(2)
    kospi, n, hs = 0.01 * g.standard_normal(800), 800, [1, 5, 20]
    ret = 1.3 * kospi + 0.01 * g.standard_normal(n)
    y = fd.forward_sum(ret, hs)
    mean, unit = np.full(y.shape, 0.001), np.full(y.shape, 0.03)
    ym, mm, um = rg.kospi_parts(kospi, hs, 60, 0.005)
    beta = rg.past_beta(ret, kospi, np.array([0, n]), {"days": 250, "min_share": 0.5, "missing": 1.0})
    e = fd.split(y, mean, beta, ym, mm) / unit
    back = mean + beta[:, None] * (ym - mm) + unit * e
    np.testing.assert_allclose(back[:-20], y[:-20], atol=1e-14)
    assert (beta[:100] == 1.0).all() and abs(beta[-1] - 1.3) < 0.3
    late, late_ret = kospi.copy(), ret.copy()
    late[501:] *= -4
    late_ret[501:] *= 7
    _, mm2, um2 = rg.kospi_parts(late, hs, 60, 0.005)
    np.testing.assert_allclose(mm2[:501], mm[:501], atol=1e-14)
    np.testing.assert_allclose(um2[:501], um[:501], atol=1e-14)
    np.testing.assert_allclose(rg.past_beta(late_ret, late, np.array([0, n]), {"days": 250, "min_share": 0.5, "missing": 1.0})[:501], beta[:501], atol=1e-9)


# ------------------------------------------------------------------ columns and penalties


def layout():
    own = ["ret1", "sens_a", "sens_b"]
    names = [*own, "shock_a", "shock_b", "level"]
    return fg.Layout.build(names, list(range(6)), np.array([False] * 3 + [True] * 3), ["a", "b"], {"r": ["ret1"], "s": ["sens_a", "sens_b"]}, CPU)


def test_a_shock_enters_only_inside_its_own_pair():
    L = layout()
    assert L.n_main == 3 and L.cols == [0, 1, 2, 3, 4] and L.group.tolist() == [0, 1, 1]
    one, two = ([L.names[i] for i in L.sets[m].tolist()] for m in ("M1", "M2"))
    assert one == ["ret1", "sens_a", "sens_b", "ret1 x sens_a", "ret1 x sens_b", "sens_a x sens_b"]
    assert two == [*one, "sens_a x shock_a", "sens_b x shock_b"]


def problem(seed=3, n=4000, p=5):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn((n, p), generator=g, dtype=torch.float64)
    pairs = torch.triu_indices(p, p, 1)
    y = 0.3 * z[:, 0] - 0.2 * z[:, 1] + 0.25 * z[:, 2] * z[:, 3] + torch.randn(n, generator=g, dtype=torch.float64)
    x = ch.design(z, pairs)
    x = x - x.mean(0)
    return x.T @ x / n, x.T @ (y - y.mean()) / n, torch.ones(x.shape[1], dtype=torch.float64), p


def test_equal_group_penalties_are_the_old_solution_and_unequal_ones_solve_their_own_problem():
    G, b, noise, p = problem()
    old = ch.solve(G, b, noise, p, [0.3], [0.45])[0][:, 0, 0]
    torch.testing.assert_close(fg.by_group(G, b, noise, torch.full((p,), 0.3, dtype=G.dtype), 0.45), old, atol=1e-9, rtol=0)
    ridge = torch.tensor([0.1, 0.1, 3.0, 3.0, 10.0], dtype=G.dtype)
    c = fg.by_group(G, b, noise, ridge, 1.0)
    assert (c[p:] == 0).all()
    torch.testing.assert_close(c[:p], torch.linalg.solve(G[:p, :p] + torch.diag(ridge), b[:p]), atol=1e-9, rtol=0)


# ------------------------------------------------------------------ corrections


def test_posterior_is_the_ridge_with_one_variance_per_column_and_zero_means_no_correction():
    g = np.random.default_rng(4)
    x, e = g.standard_normal((200, 3)), g.standard_normal(200)
    A, r = torch.as_tensor(x.T @ x)[None], torch.as_tensor(x.T @ e)[None]
    t = torch.tensor([0.5, 0.01, 0.0], dtype=torch.float64)
    d = fg.posterior(A, r, t)[0].numpy()
    want = np.linalg.solve(x[:, :2].T @ x[:, :2] + np.diag([2.0, 100.0]), x[:, :2].T @ e)
    np.testing.assert_allclose(d, [*want, 0.0], atol=1e-10)
    assert (fg.posterior(A, r, 0 * t) == 0).all()


def test_quasi_demeaning_equals_the_step_of_the_earlier_sector():
    g = np.random.default_rng(5)
    day, k = np.repeat(np.arange(120), 4), 480
    x = g.standard_normal((k, 2))
    e = 0.2 * x[:, 0] + np.repeat(g.standard_normal(120), 4) + g.standard_normal(k)
    weight = np.full(k, 1.0)
    old, info = ch.correction(x, e, day, weight, 1)
    phi = torch.as_tensor(np.column_stack([np.ones(k), x]))
    unit = torch.zeros(k, dtype=torch.long)
    a, b = fg.quasi_demeaned(phi, torch.as_tensor(e), unit, torch.as_tensor(day), 1)
    A, r = fg.cross(a, b, torch.as_tensor(weight), unit, 1)
    new = fg.posterior(A, r, torch.full((3,), info["ratio"], dtype=torch.float64))[0].numpy()
    np.testing.assert_allclose(new, old, atol=1e-8)


def test_the_quadratic_validation_error_equals_the_error_of_the_forecasts():
    g = torch.Generator().manual_seed(6)
    r = lambda *n: torch.randn(n, generator=g, dtype=torch.float64)  # noqa: E731
    n, p, stocks = 600, 4, 5
    phi, e, stock, w = r(n, p), r(n), torch.arange(n) % stocks, torch.full((n,), 1.0, dtype=torch.float64)
    sec = torch.tensor([0, 0, 1, 1, 1])
    A_s, r_s = fg.cross(phi, e, w, sec[stock], 2)
    A_i, r_i = fg.cross(phi, e, w, stock, stocks)
    v, ev, sv = r(200, p), r(200), torch.arange(200) % stocks
    H, q = fg.cross(v, ev, w[:200] / 200, sv, stocks)
    s = fg.State(A_s, r_s, A_i, r_i, sec, H, q, float((ev**2).mean()), torch.tensor([1, 0, 0, 1]), 200)
    ts, ti = torch.tensor([0.01, 0.002], dtype=torch.float64), torch.tensor([0.003, 0.0], dtype=torch.float64)
    d = fg.posterior(A_s, r_s, ts[s.group])[sec]
    d = d + fg.posterior(A_i, r_i - (A_i @ d[:, :, None])[:, :, 0], ti[s.group])
    assert s.error(ts, ti) == pytest.approx(float(((ev - (v * d[sv]).sum(1)) ** 2).mean()), abs=1e-12)
    assert s.error(0 * ts, 0 * ti) == pytest.approx(s.c)


def test_the_search_keeps_the_strong_value_when_nothing_is_gained():
    x, e = fg.Search(2).run([1, 1], [[3, 2, 1], [3, 2, 1]], lambda v: (v[0] - 2) ** 2)
    assert x == [2, 3] and e == 0


# ------------------------------------------------------------------ joining the parts


def joined(lam_history: bool, change=None):
    """Two test windows of 250 days, one horizon, one stock of the list and Samsung."""
    g = np.random.default_rng(7)
    n, first = 700, 200
    day, member = np.tile(np.arange(n), 2), np.repeat([True, False], n)
    at_of = lambda k: np.flatnonzero((day >= first + 250 * k) & (day < first + 250 * (k + 1)))  # noqa: E731
    m = 0.01 * g.standard_normal((n, 1))
    y, r0 = 0.02 * g.standard_normal((2 * n, 1)), 0.001 * g.standard_normal((2 * n, 1))
    if change is not None:
        y[day >= change], m[change:] = 5.0, 5.0
    u = SimpleNamespace(hs=[1], day=day, member=member, base={"window": {"first_test": first, "step": 250}})
    s = SimpleNamespace(u=u, unit=np.full((2 * n, 1), 0.02), y=y, r0=r0, mean=np.zeros((2 * n, 1)), ym=m, mm=np.zeros((n, 1)), um=np.full((n, 1), 0.01), b=np.full((2 * n, 1), 0.7))
    q = np.random.default_rng(8)
    grid, res, mk = [], [], []
    for k in range(2):
        at = at_of(k)
        grid.append(({"at": at} | {f"{a}/{w}/1": q.standard_normal(len(at)) for a in ("M1", "M2", "M3") for w in rg.WAYS}, {}))
        signal = y[at, 0] / 0.02 if lam_history else -y[at, 0] / 0.02
        res.append(({"at": at} | {f"M6/{w}/1": np.where(np.abs(signal) < 100, signal, 0.0) for w in rg.WAYS}, {}))
        mk.append(({f"{w}/1": (1 if lam_history else -1) * np.where(np.abs(m[first + 250 * k : first + 250 * (k + 1), 0]) < 1, m[first + 250 * k : first + 250 * (k + 1), 0], 0) / 0.01 for w in rg.WAYS}, {}))
    keep, rg.WINDOWS = rg.WINDOWS, range(2)
    try:
        return s, *rg.together(s, grid, grid, mk, None, res)
    finally:
        rg.WINDOWS = keep


def test_without_history_or_with_a_wrong_history_m4_is_m3_and_m6_is_r0():
    s, at, F, lam = joined(False)
    assert all(q["lambda_m"] == 0 and q["lambda_g"] == 0 for q in lam)
    np.testing.assert_array_equal(F["M4/A/1"], F["M3/A/1"])
    np.testing.assert_array_equal(F["M6/A/1"], F["M0/A/1"])
    np.testing.assert_allclose(F["M0/A/1"] * s.unit[at, 0], s.r0[at, 0], atol=1e-15)


def test_lambda_uses_ended_labels_of_earlier_windows_only():
    _, at, F, lam = joined(True)
    a = [q for q in lam if q["way"] == "A"]
    assert (a[0]["lambda_m"], a[0]["lambda_g"]) == (0.0, 0.0) and a[1]["lambda_m"] > 0.9 and a[1]["lambda_g"] > 0.9
    late = [q for q in joined(True, change=449)[3] if q["way"] == "A"]          # the label of day 449 ends on day 450, the first of window 1
    assert late[1]["lambda_m"] == pytest.approx(a[1]["lambda_m"], abs=1e-12)
