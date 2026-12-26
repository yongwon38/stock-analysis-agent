"""Gaussian shrinkage of the product coefficients (RB-SPEC §5). Units: target / its robust scale, standardized products."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

Float = np.ndarray


def gaussian_posterior(
    z: Float, error: Float, noise_var: Float,
    prior_mean: Float, prior_precision: Float,
) -> tuple[Float, Float]:
    """Exact Gaussian conditional posterior, returns mean and covariance."""
    # REQ: RB-SPEC-§10.2 (the example of the spec, unchanged)
    if z.ndim != 2:
        raise ValueError("z must be [n,q]")
    n, q = z.shape
    if (error.shape != (n,) or noise_var.shape != (n,)
            or prior_mean.shape != (q,) or prior_precision.shape != (q, q)):
        raise ValueError("Invalid shapes")
    if not all(np.isfinite(x).all() for x in
               (z, error, noise_var, prior_mean, prior_precision)):
        raise ValueError("Nonfinite posterior inputs")
    if np.any(noise_var <= 0):
        raise ValueError("Positive observation variances required")
    if not np.allclose(prior_precision, prior_precision.T):
        raise ValueError("Prior precision not symmetric")
    np.linalg.cholesky(prior_precision)
    w = 1.0 / noise_var
    precision = prior_precision + z.T @ (w[:, None] * z)
    rhs = prior_precision @ prior_mean + z.T @ (w * error)
    chol = np.linalg.cholesky(precision)
    mean = np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))
    inv_chol = np.linalg.solve(chol, np.eye(q))
    cov = inv_chol.T @ inv_chol
    return mean, (cov + cov.T) / 2.0


def shape(diff: Float, kappa: float) -> Float:
    """I + kappa D'D: tau^2 times the prior precision."""
    # REQ: RB-SPEC-§5.2
    return np.eye(diff.shape[1]) + kappa * diff.T @ diff


def log_posterior(th: Float, g: Float, r: Float, yy: float, n: int, group: Float, k0: Float, s_tau: float) -> tuple[Float, Float]:
    """(log p(theta | e) with the coefficients integrated out, their conditional mean) for theta [m, groups + 1]:
    log tau of every group and log sigma. g = Z'Z, r = Z'e."""
    tau, s2 = np.exp(th[:, :-1]), np.exp(2 * th[:, -1])
    inv = 1 / tau[:, group]
    a = k0 * inv[:, :, None] * inv[:, None, :] + g / s2[:, None, None]
    b = r / s2[:, None]
    chol = np.linalg.cholesky(a)
    w = np.linalg.solve(chol, b[:, :, None])
    mean = np.linalg.solve(chol.transpose(0, 2, 1), w)[:, :, 0]
    ml = (-n * th[:, -1] - 0.5 * yy / s2 + np.log(inv).sum(1) - np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(1) + 0.5 * (w[:, :, 0] ** 2).sum(1))
    return ml + (-0.5 * tau ** 2 / s_tau ** 2 + th[:, :-1]).sum(1), mean


def hierarchical(z: Float, e: Float, group: Float, k0: Float, c: dict, seed: int) -> dict:
    """tau of each pair ~ half-normal: posterior mean over tau and sigma by Metropolis steps on 16 chains, and the
    plug-in at the posterior mode (empirical Bayes)."""
    # REQ: RB-SPEC-§5.2 (hierarchical tau; full marginal against the plug-in)
    g, r, yy, n, m = z.T @ z, z.T @ e, float(e @ e), len(e), int(group.max()) + 1
    f = lambda th: log_posterior(th, g, r, yy, n, group, k0, c["sigma_tau"])  # noqa: E731
    start = np.append(np.full(m, np.log(c["sigma_tau"] * 0.7)), 0.5 * np.log(yy / n))
    eps = 1e-4 * np.eye(m + 1)

    def loss(th):
        p = f(np.concatenate([th[None], th + eps, th - eps]))[0]
        return -p[0], -(p[1:m + 2] - p[m + 2:]) / 2e-4

    mode = minimize(loss, start, jac=True, method="L-BFGS-B", bounds=[(-12, 1)] * m + [(-5, 5)]).x
    rng, k, s_tau = np.random.default_rng(seed), c["chains"], c["sigma_tau"]
    draw = lambda *s: np.log(np.abs(rng.standard_normal(s)) * s_tau + 1e-12)  # noqa: E731 - the half-normal prior itself
    prior = lambda th: (-0.5 * np.exp(2 * th[:, :-1]) / s_tau ** 2 + th[:, :-1]).sum(1)  # noqa: E731
    th = np.column_stack([draw(k, m), start[-1] + rng.standard_normal(k) / np.sqrt(n)])
    lp, mean = f(th)
    lp = lp - prior(th)
    kept, total, sign, taus, acc = 0, 0.0, 0.0, [], 0.0
    for i in range(c["steps"]):
        # some scales are drawn again from their prior, so the acceptance ratio is the ratio of the likelihoods
        new = np.where(rng.random((k, m + 1)) < c["redraw"] / m, np.column_stack([draw(k, m), th[:, -1]]), th)
        new[:, -1] += rng.standard_normal(k) / np.sqrt(2 * n)
        lq, mq = f(new)
        lq = lq - prior(new)
        take = np.log(rng.random(k)) < lq - lp
        th, lp, mean = np.where(take[:, None], new, th), np.where(take, lq, lp), np.where(take[:, None], mq, mean)
        acc += take.mean()
        if i >= c["burn"]:
            kept, total, sign = kept + 1, total + mean.mean(0), sign + (mean > 0).mean(0)
            taus.append(np.exp(th[:, :-1]))
    t = np.stack(taus)  # [draws, chains, groups]
    within, between = t.var(0, ddof=1).mean(0), t.mean(0).var(0, ddof=1)
    return {"mean": total / kept, "plug_in": f(mode[None])[1][0], "tau": t.mean((0, 1)), "mean_positive": sign / kept,
            "rhat": float(np.sqrt((within + between) / within).max()), "accept": acc / c["steps"]}
