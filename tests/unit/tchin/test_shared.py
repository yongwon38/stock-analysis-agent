"""Shared products: the integrated likelihood and means equal the dense Gaussian, the noise keeps its size and loses its mean."""
import numpy as np
import torch
import yaml

from src.tchin.rb import shared as H


def problem(seed=0, A=5, q=4, n=60):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((A, n, q))
    return z, rng.standard_normal((A, n)) + 0.5 * z[:, :, 0], np.array([0, 0, 1, 2]), np.array([True, True, False, False, False])


def test_integrated_likelihood_and_means_match_the_dense_gaussian():
    z, e, pair, semi = problem()
    A, n, q = z.shape
    d = np.zeros((1, q))
    d[0, :2] = -1, 1
    k0 = np.eye(q) + d.T @ d
    values = []
    for th in (np.array([0.3, 0.1, 0.05, 0.7, 0.4, np.log(1.2)]), np.array([0.02, -0.4, 0.2, 0.0, 1.1, np.log(0.9)])):   # a negative and a zero scale too
        tau, w1, w2, s = th[:3][pair], th[3], th[4], np.exp(th[5])
        prior = np.linalg.inv(k0) * np.outer(tau, tau)
        same = np.equal.outer(semi, semi)
        cov = np.kron(1 + w1 ** 2 * same + w2 ** 2 * np.eye(A), prior)
        Z = np.zeros((A * n, A * q))
        for i in range(A):
            Z[i * n:(i + 1) * n, i * q:(i + 1) * q] = z[i]
        V, y = Z @ cov @ Z.T + s ** 2 * np.eye(A * n), e.ravel()
        want = -0.5 * np.linalg.slogdet(V)[1] - 0.5 * y @ np.linalg.solve(V, y)
        mean = (cov @ Z.T @ np.linalg.solve(V, y)).reshape(A, q)
        t = lambda x: torch.tensor(x, dtype=torch.float64)[None]  # noqa: E731
        S = H.root(torch.tensor(k0, dtype=torch.float64), torch.tensor(pair)).numpy()
        x = z @ S
        lp, got = H.marginal(t(th), t(np.einsum("anq,anr->aqr", x, x)), t(np.einsum("anq,an->aq", x, e)), t((e ** 2).sum())[0:1].reshape(1), t(float(A * n)).reshape(1),
                             torch.tensor(pair), torch.tensor(semi))
        np.testing.assert_allclose(got[0].numpy() @ S.T, mean, atol=1e-9)
        values.append(float(lp) - want)
    assert abs(values[0] - values[1]) < 1e-8


def test_sampler_finds_a_shared_effect_and_stays_near_zero_without_one():
    rng = np.random.default_rng(2)
    z, semi = rng.standard_normal((12, 400, 6)), torch.arange(12) < 3
    c = {"chains": 8, "steps": 150, "burn": 50, "leapfrog": 6, "sigma_tau": 0.1, "spread": 1.0}
    e = np.stack([rng.standard_normal((12, 400)) + b * z[:, :, 1] for b in (0.15, 0.0)])
    t = lambda x: torch.tensor(np.asarray(x, float), dtype=torch.float64)  # noqa: E731
    got = H.sample(t(np.stack([np.einsum("anq,anr->aqr", z, z)] * 2)), t(np.einsum("anq,lan->laq", z, e)), t((e ** 2).sum((1, 2))), t([4800, 4800]), torch.arange(6), torch.eye(6, dtype=torch.float64), semi, c, 150, 0)
    b = got["coef"].numpy()
    assert abs(b[0, :, 1].mean() - 0.15) < 0.04 and np.abs(b[1]).max() < 0.06 and np.abs(b[0][:, [0, 2, 3, 4, 5]]).max() < 0.08
    assert float(got["rhat"].max()) < 1.1


def test_noise_has_one_sign_per_day_and_samsung_keeps_the_stated_size():
    u = np.random.default_rng(0).standard_normal((4, 300))
    s = H.day_signs(u, np.random.default_rng(1)) / u
    assert (s == s[0]).all() and set(np.unique(s.round(9))) == {-1.0, 1.0}
    semi = np.array([True, True, False, False])
    for k in ("similar", "semiconductor_only", "samsung_only"):
        assert H.coefficients(k, semi, 0.5, np.random.default_rng(3))[0] == 1
    assert H.coefficients("samsung_only", semi, 0.5, np.random.default_rng(3))[1:].tolist() == [0, 0, 0]
    assert H.coefficients("semiconductor_only", semi, 0.5, np.random.default_rng(3))[2:].tolist() == [0, 0]


def test_fixed_configuration_has_85_labels_and_a_penalty():
    c = yaml.safe_load(H.CONFIG.read_text(encoding="utf-8"))
    assert len(H.cells(c)) * len(c["seeds"]) == 85 and H.c_pen(c) == 3.0


def test_same_day_correlation():
    rng = np.random.default_rng(5)
    x = np.sqrt(0.3) * rng.standard_normal(4000) + np.sqrt(0.7) * rng.standard_normal((10, 4000))
    assert abs(H.same_day(x) - 0.3) < 0.03 and H.same_day(rng.standard_normal((10, 4000))) < 0.01


def test_noise_check_sees_errors_that_grow_with_the_input():
    from src.tchin.rb.shared_read import noise_check

    rng = np.random.default_rng(6)
    z, e = rng.standard_normal((20000, 2)), rng.standard_normal(20000)
    assert np.abs(noise_check(z, e)[1] - 1).max() < 0.05
    assert noise_check(z, e * np.abs(z[:, 0]))[1][0] > 2
