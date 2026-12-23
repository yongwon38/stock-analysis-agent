"""Partially pooled horizon coefficients and the Student-t location-scale output.

# REQ: SPEC-§3.1-01~05, PAPER-§4.1-01~03, SPEC-§3.2-01~04, PAPER-§4.2-01~03
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

POOLING = ("partial", "shared", "independent")
SCALE_LINKS = ("exp", "clamp", "softplus")  # exp is the model; the others are controls (SPEC-§3.2-02)
LOG_SCALE_LIMIT = 4.0
SOFTPLUS_EPS = 1e-3


class PooledCoefficient(nn.Module):
    """beta[S, h, ...] = beta_bar[S, ...] + delta[S, h, ...]; ``omega_h`` is the Gaussian-prior MAP penalty.

    shared: delta = 0. independent: beta_bar = 0 and delta is not penalized by Omega_H. Everything starts at 0,
    so an untrained model forecasts the training mean.
    """

    def __init__(self, n_terms: int, n_horizons: int, *shape: int, pooling: str, tau: float, device=None):
        super().__init__()
        if pooling not in POOLING:
            raise ValueError(f"pooling must be one of {POOLING}")
        self.pooling, self.tau, self.n_horizons = pooling, float(tau), n_horizons
        self.bar = None if pooling == "independent" else nn.Parameter(torch.zeros(n_terms, 1, *shape, device=device))
        self.delta = None if pooling == "shared" else nn.Parameter(
            torch.zeros(n_terms, n_horizons, *shape, device=device))

    def forward(self) -> Tensor:
        if self.delta is None:
            return self.bar.expand(-1, self.n_horizons, *self.bar.shape[2:])
        return self.delta if self.bar is None else self.bar + self.delta

    def omega_h(self) -> Tensor:
        if self.pooling != "partial":
            return next(self.parameters()).new_zeros(())
        return self.delta.square().sum() / (2 * self.tau**2)


class StudentT(NamedTuple):
    loc: Tensor        # [B, H]
    log_scale: Tensor  # [B, H]
    df: Tensor         # [H]

    @property
    def scale(self) -> Tensor:
        return self.log_scale.exp()


def link_log_scale(eta: Tensor, link: str) -> Tensor:
    if link == "exp":
        return eta
    if link == "clamp":
        return eta.clamp(-LOG_SCALE_LIMIT, LOG_SCALE_LIMIT)
    if link == "softplus":
        return torch.log(softplus(eta) + SOFTPLUS_EPS)
    raise ValueError(f"scale link must be one of {SCALE_LINKS}")


def degrees_of_freedom(d: Tensor) -> Tensor:
    return 2.0 + softplus(d)
