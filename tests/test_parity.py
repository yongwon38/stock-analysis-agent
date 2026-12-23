"""Cached and vectorized computations equal their direct definitions.

# REQ: SPEC-§9-01, PAPER-§8.2-05 (cache parity), SPEC-§5-15, PAPER-§5.2-09, SPEC-§2.2-01, SPEC-§2.3-01, SPEC-§3.2-07
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import stats

from src.tchin.model.heads import StudentT
from src.tchin.model.interactions import TCHIN, CoreConfig
from src.tchin.model.temporal_basis import TemporalBasis
from src.tchin.train.losses import data_loss, student_t_nll
from tests.test_basis import toy

LOOKBACK = 30


def randomized(basis, cfg, n_h=3, seed=1):
    torch.manual_seed(seed)
    model = TCHIN(basis, n_h, cfg).double()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.3)
    return model


def test_cached_z_equals_the_window_definition():
    X, miss, layout = toy()
    basis, z = TemporalBasis.fit(X, miss, torch.arange(300), layout, LOOKBACK, 8)
    rows = torch.tensor([29, 100, 399])
    idx = rows[:, None] + torch.arange(-LOOKBACK + 1, 1)
    assert torch.allclose(basis.project_windows(X[idx], miss[idx]), z[rows], atol=1e-10)
    assert torch.allclose(basis.project(X, miss)[29:], z[29:], atol=1e-10)
    # literal double sum over lags, one basis column
    b = basis.day_values(X, miss)
    manual = sum(basis.psi[lag, 2] * b[100 - lag, 5] for lag in range(LOOKBACK))
    assert torch.isclose((manual - basis.z_mean[5, 2]) / basis.z_scale[5, 2], z[100, 5, 2])


def test_vectorized_interactions_equal_the_written_formula():
    X, miss, layout = toy()
    basis, z = TemporalBasis.fit(X, miss, torch.arange(300), layout, LOOKBACK, 8)
    cfg = CoreConfig(rank=3, gate="signed", n_states=2, triples=((0, 1, 3),))
    m = randomized(basis, cfg)
    ref = z[29:200]
    x = z[[250]]
    t = m.terms(x, ref)["mu"]
    u = m.encoders["mu"](x)[0]
    for order in (2, 3):
        o = m.inter[f"mu{order}"]
        alpha, gamma, g = o.alpha(), o.gamma(), m.gates[str(order)](x, ref)[0]
        for a, atom in enumerate(o.atoms.tolist()):
            for h in range(3):
                base = sum(alpha[a, h, r] * torch.stack([u[j, r] for j in atom]).prod() for r in range(3))
                full = sum((alpha[a, h, r] + sum(gamma[a, h, r, k] * g[a, k] for k in range(2)))
                           * torch.stack([u[j, r] for j in atom]).prod() for r in range(3))
                assert torch.isclose(t.inter[order][0, a, h], base)
                assert torch.isclose(t.inter[order][0, a, h] + t.context[order][0, a, h], full)


def test_student_t_nll_matches_scipy_and_masks_labels():
    rng = np.random.default_rng(0)
    y, mu, ls = rng.standard_normal((3, 50, 2))
    nu = np.array([3.0, 12.0])
    d = StudentT(*(torch.tensor(a) for a in (mu, ls, nu)))
    want = -stats.t.logpdf(y, nu, mu, np.exp(ls))
    np.testing.assert_allclose(student_t_nll(torch.tensor(y), d).numpy(), want, rtol=1e-10)
    y[:20, 1] = np.nan  # REQ: SPEC-§3.2-09 — each horizon averages over its own valid labels
    got = data_loss(torch.tensor(y), d, torch.tensor([1.0, 2.0], dtype=torch.float64))
    assert np.isclose(float(got), want[:, 0].mean() + 2 * want[20:, 1].mean())
