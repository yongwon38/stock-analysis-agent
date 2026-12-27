"""Masked Student-t objective and structural penalties.

# REQ: SPEC-§3.2-07~12, PAPER-§4.2-04~06, SPEC-§3.1-02

The horizon-weighted sum of NLLs is a marginal composite objective, not a joint likelihood (SPEC-§3.2-12).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from src.tchin.model.encoder import BasisProjection
from src.tchin.model.heads import StudentT
from src.tchin.model.interactions import TCHIN
from src.tchin.model.temporal_basis import TemporalBasis

OBJECTIVES = ("nll", "nll_mse", "nll_huber", "mse")  # mse: location only (src/tchin/gl); the two before it are the point-loss controls of SPEC-§3.2-11


@dataclass(frozen=True)
class Penalty:
    lambda_h: float = 1e-3  # partial pooling
    lambda_2: float = 1e-3  # pair group shrinkage
    lambda_3: float = 1e-3  # third-order group shrinkage
    lambda_l: float = 1e-3  # lag smoothness
    lambda_g: float = 1e-3  # gate size
    lambda_a: float = 1e-3  # asset deviations (panel only)


def student_t_nll(y: Tensor, dist: StudentT) -> Tensor:
    """Row-wise l_h [B, H], constants included. y must be finite."""
    nu = dist.df
    r = (y - dist.loc) * torch.exp(-dist.log_scale)
    return (dist.log_scale + (nu + 1) / 2 * torch.log1p(r.square() / nu)
            + 0.5 * torch.log(nu * math.pi) + torch.lgamma(nu / 2) - torch.lgamma((nu + 1) / 2))


def masked_horizon_means(loss: Tensor, valid: Tensor) -> Tensor:
    """sum(m * l) / sum(m) per horizon; 0 for a horizon without a valid label in the batch."""
    return torch.where(valid, loss, torch.zeros_like(loss)).sum(0) / valid.sum(0).clamp(min=1)


def weighted_mse(y: Tensor, loc: Tensor, row_weight: Tensor) -> Tensor:
    """Per horizon sum(w (y - loc)^2) / sum(w) over the finite labels; w = 1 / stocks of the day gives each day weight one."""
    valid = torch.isfinite(y)
    w = torch.where(valid, row_weight, torch.zeros_like(row_weight))
    se = (torch.where(valid, y, torch.zeros_like(y)) - loc).square()
    return (w * se).sum(0) / w.sum(0).clamp(min=1e-12)


def data_loss(y: Tensor, dist: StudentT, weights: Tensor, objective: str = "nll", point_weight: float = 1.0,
              row_weight: Tensor | None = None) -> Tensor:
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    if objective == "mse":
        return (weights * weighted_mse(y, dist.loc, torch.ones_like(y) if row_weight is None else row_weight)).sum()
    valid = torch.isfinite(y)
    y0 = torch.where(valid, y, torch.zeros_like(y))
    loss = student_t_nll(y0, dist)
    if objective == "nll_mse":
        loss = loss + point_weight * (y0 - dist.loc).square()
    elif objective == "nll_huber":
        loss = loss + point_weight * torch.nn.functional.huber_loss(dist.loc, y0, reduction="none")
    return (weights * masked_horizon_means(loss, valid)).sum()


def _group_norms(coef: Tensor) -> Tensor:
    return (coef.flatten(1).square().sum(1) + 1e-12).sqrt().sum()


def penalties(model: TCHIN, basis: TemporalBasis) -> dict[str, Tensor]:
    """Omega_H, Omega_2, Omega_3, Omega_L, Omega_G and the asset deviation size (unweighted)."""
    zero = model.raw_df.new_zeros(())
    out = {k: zero for k in ("h", "2", "3", "l", "g", "a")}
    for b in model.beta.values():
        out["h"] = out["h"] + b.omega_h()
    for key, order in model.inter.items():
        out["h"] = out["h"] + order.alpha.omega_h()
        out[key[-1]] = out[key[-1]] + _group_norms(order.alpha())
        if order.gamma is not None:
            out["h"] = out["h"] + order.gamma.omega_h()
            out["g"] = out["g"] + order.gamma().square().sum()
    for enc in model.encoders.values():
        if isinstance(enc, BasisProjection):  # second differences along the lag basis index
            out["l"] = out["l"] + torch.diff(basis.lag_coefficients(enc.W), n=2, dim=1).square().sum()
    if model.asset is not None:
        out["a"] = model.asset.omega_a()
    return out


def total_penalty(model: TCHIN, basis: TemporalBasis, lam: Penalty) -> Tensor:
    o = penalties(model, basis)
    return (lam.lambda_h * o["h"] + lam.lambda_2 * o["2"] + lam.lambda_3 * o["3"] + lam.lambda_l * o["l"]
            + lam.lambda_g * o["g"] + lam.lambda_a * o["a"])
