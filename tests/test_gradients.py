"""Automatic derivatives of the forecast agree with central differences on the input path.

# REQ: SPEC-§9-01, PAPER-§8.2-05 (미분-차분 일치), PAPER-§6.2-02, SPEC-§6.2-01, SPEC-§6.2-04, SPEC-§4-01
"""
from __future__ import annotations

import torch

from src.tchin.model.heads import StudentT
from src.tchin.model.interactions import CoreConfig
from src.tchin.model.temporal_basis import TemporalBasis
from src.tchin.train.losses import student_t_nll
from tests.test_basis import toy
from tests.test_parity import LOOKBACK, randomized


def forecast_fn():
    X, miss, layout = toy()
    basis, z = TemporalBasis.fit(X, miss, torch.arange(300), layout, LOOKBACK, 8)
    model = randomized(basis, CoreConfig(rank=3, gate="signed"))
    idx = torch.arange(331, 361)
    window, m = X[idx], miss[idx]
    return window, lambda w: model(basis.project_windows(w[None], m[None]), z[29:300]).loc[0, 1]


def test_first_and_mixed_derivatives_match_differences():
    w, f = forecast_fn()
    grad = torch.autograd.functional.jacobian(f, w)
    d = 1e-4

    def moved(*changes):
        out = w.clone()
        for (day, j), s in changes:
            out[day, j] += s * d
        return f(out)

    for a, b in [((29, 2), (20, 3)), ((25, 4), (10, 2)), ((28, 0), (28, 4))]:
        fd = (moved((a, 1)) - moved((a, -1))) / (2 * d)
        assert torch.isclose(grad[a], fd, rtol=1e-4, atol=1e-7)
        x = torch.stack([w[a], w[b]]).requires_grad_()

        def at(v, a=a, b=b):
            out = w.clone()
            out[a], out[b] = v[0], v[1]
            return f(out)

        mixed = torch.autograd.functional.hessian(at, x)[0, 1]
        fd2 = (moved((a, 1), (b, 1)) - moved((a, 1), (b, -1)) - moved((a, -1), (b, 1))
               + moved((a, -1), (b, -1))) / (4 * d * d)
        assert torch.isclose(mixed, fd2, rtol=1e-2, atol=1e-5)


def test_pseudo_residual_is_the_negative_location_gradient():
    y = torch.tensor([[0.3, -4.0]], dtype=torch.float64)
    mu = torch.zeros(1, 2, dtype=torch.float64, requires_grad=True)
    d = StudentT(mu, torch.tensor([[0.1, -0.2]], dtype=torch.float64), torch.tensor([4.0, 9.0], dtype=torch.float64))
    student_t_nll(y, d).sum().backward()
    want = (d.df + 1) * (y - mu) / (d.df * d.scale**2 + (y - mu) ** 2)
    assert torch.allclose(-mu.grad, want.detach())
