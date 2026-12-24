"""Optional Student-t distribution around a frozen mean (RA-SPEC §8.2, stage R4; run only after the gates pass).

Pure:   the mean is fixed, a scale head (softplus + floor) and nu > 2 are fitted on realized returns.
GARCH:  an independently fitted standard deviation is converted to the t scale; it never teaches the mean.
Joint:  NLL also moves a correction of the mean; rejected when the mean MSE gets worse.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

from src.tchin.evaluation import calibration as cal

FLOOR = 1e-2   # in units of s_h
NU_MIN = 2.05


def t_scale_from_sd(sd: np.ndarray, nu: np.ndarray | float) -> np.ndarray:
    """sigma = sd * sqrt((nu - 2) / nu); the t scale is not a standard deviation."""
    if np.any(np.asarray(nu) <= 2):
        raise ValueError("nu must exceed 2")
    return np.asarray(sd) * np.sqrt((np.asarray(nu) - 2) / np.asarray(nu))


def sd_from_t_scale(sigma: np.ndarray, nu: np.ndarray | float) -> np.ndarray:
    return np.asarray(sigma) * np.sqrt(np.asarray(nu) / (np.asarray(nu) - 2))


class ScaleHead(nn.Module):
    """One horizon: sigma(x) = floor + softplus(w'x + b), nu = 2.05 + softplus(a), optional mean shift (joint)."""

    def __init__(self, n_x: int, joint: bool = False) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_x))
        self.b = nn.Parameter(torch.tensor(0.5))
        self.a = nn.Parameter(torch.tensor(3.0))
        self.shift = nn.Parameter(torch.zeros(n_x)) if joint else None

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        shift = x @ self.shift if self.shift is not None else x.new_zeros(len(x))
        return shift, FLOOR + softplus(x @ self.w + self.b), NU_MIN + softplus(self.a)


@dataclass
class Fitted:
    head: ScaleHead
    best_step: int

    @torch.no_grad()
    def __call__(self, x: np.ndarray, mean: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(loc, scale, nu) in return units."""
        shift, sig, nu = self.head(torch.as_tensor(x, dtype=torch.float64))
        return mean + s * shift.numpy(), s * sig.numpy(), np.full(len(x), float(nu))


def fit_scale(x: np.ndarray, resid: np.ndarray, x_val: np.ndarray, resid_val: np.ndarray, joint: bool = False,
              steps: int = 500, lr: float = 0.02, l2: float = 1e-3, seed: int = 0) -> Fitted:
    """``resid`` = (y - frozen mean) / s from out-of-sample means. Early stopping on the later validation rows."""
    torch.manual_seed(seed)
    head = ScaleHead(x.shape[1], joint).double()
    xt, rt, xv, rv = (torch.as_tensor(a, dtype=torch.float64) for a in (x, resid, x_val, resid_val))

    def nll(a: Tensor, r: Tensor) -> Tensor:
        shift, sig, nu = head(a)
        return -torch.distributions.StudentT(nu, shift, sig).log_prob(r).mean()

    opt = torch.optim.Adam(head.parameters(), lr=lr)
    best, state, at = float("inf"), None, 0
    for step in range(steps + 1):
        with torch.no_grad():
            v = float(nll(xv, rv))
        if v < best:
            best, state, at = v, {k: p.clone() for k, p in head.state_dict().items()}, step
        elif step - at > 60:
            break
        opt.zero_grad()
        loss = nll(xt, rt) + l2 * head.w.square().sum()
        if head.shift is not None:
            loss = loss + l2 * head.shift.square().sum()
        loss.backward()
        opt.step()
    head.load_state_dict(state)
    return Fitted(head, at)


def accept_joint(y: np.ndarray, frozen_mean: np.ndarray, joint_mean: np.ndarray) -> bool:
    """The joint fit is rejected when it makes the mean worse, whatever its NLL."""
    return bool(np.mean((y - joint_mean) ** 2) <= np.mean((y - frozen_mean) ** 2))


def check_distribution(y: np.ndarray, loc: np.ndarray, sigma: np.ndarray, nu: np.ndarray, level: float = 0.05) -> dict:
    """NLL, CRPS, coverage, PIT and VaR breach. These never stand in for the mean's R2."""
    d = cal.Dist("t", loc, sigma, nu)
    u = cal.pit(y, d)
    return {"nll": cal.nll(y, d), "crps": cal.crps(y, d),
            **{f"coverage_{k}": v for k, v in cal.coverage(y, d).items()},
            "pit_mean": float(np.mean(u)), "pit_sd": float(np.std(u)), f"var_breach_{level}": float(np.mean(u < level))}
