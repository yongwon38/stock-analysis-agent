"""One T-CHIN fit on one contiguous block: fold-fitted basis, AdamW, early stopping on the search segment.

# REQ: SPEC-§9-02 (AdamW, B = 32~128, L = 120, q = 8, R = 8), SPEC-§1.2-06, SPEC-§8.1-02, SPEC-§5-03
# REQ: DEVIATIONS.md SPEC-§8.2-11 (one seed)

Labels are standardized per horizon with the fitting rows' mean and std; loc and scale are mapped back, so the
reported Student-t is in log-return units.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import Tensor

from src.tchin.model.interactions import TCHIN, CoreConfig
from src.tchin.model.temporal_basis import GroupLayout, TemporalBasis
from src.tchin.models.baselines.base import fit_residual_t
from src.tchin.train.losses import Penalty, data_loss, total_penalty

NU_START_MAX = 30.0  # start value only; nu_h is learned
N_REFERENCE = 512  # evenly spaced fitting rows: the fold reference that centers the gate (SPEC-§2.3-02)


@dataclass(frozen=True)
class TrainConfig:
    lookback: int = 120
    q: int = 8
    d_b: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 128
    max_steps: int = 2000
    val_every: int = 25
    patience: int = 8
    seed: int = 0
    objective: str = "nll"
    point_weight: float = 1.0


def split_params(params: dict) -> tuple[TrainConfig, CoreConfig, Penalty]:
    """Flat config mapping -> the three dataclasses; unknown keys raise."""
    out, used = [], set()
    for cls in (TrainConfig, CoreConfig, Penalty):
        names = {f.name for f in fields(cls)}
        out.append(cls(**{k: v for k, v in params.items() if k in names}))
        used |= names
    unknown = sorted(set(params) - used)
    if unknown:
        raise ValueError(f"unknown T-CHIN config keys: {unknown}")
    return tuple(out)


@dataclass
class TchinFit:
    model: TCHIN
    basis: TemporalBasis
    z: Tensor             # [n, C, q] of the block the basis was fitted on
    v: Tensor | None      # [n, C] day cache (TCN control only)
    ref_rows: Tensor
    y_mean: np.ndarray
    y_std: np.ndarray
    best_step: int
    steps_run: int
    stopped_early: bool
    val_curve: list[float]

    def inputs(self, rows: Tensor) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        z_ref = self.z[self.ref_rows] if len(self.model.gates) else None
        return (self.z[rows], z_ref, *(_day_windows(self.v, r, self.basis.lookback)
                                       for r in (rows, self.ref_rows)))

    @torch.no_grad()
    def forecast(self, batch: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(loc [n, H], scale [n, H], df [H]) in label units; NaN on rows without a full window."""
        self.model.eval()
        n, first = len(self.z), self.basis.lookback - 1
        loc = np.full((n, len(self.y_mean)), np.nan)
        scale = loc.copy()
        for rows in torch.arange(first, n, device=self.z.device).split(batch):
            d = self.model(*self.inputs(rows))
            at = rows.cpu().numpy()
            loc[at] = self.y_mean + self.y_std * d.loc.double().cpu().numpy()
            scale[at] = self.y_std * d.scale.double().cpu().numpy()
        return loc, scale, d.df.double().cpu().numpy()


def _day_windows(v: Tensor | None, rows: Tensor, lookback: int) -> Tensor | None:
    if v is None:
        return None
    return v[rows[:, None] + torch.arange(-lookback + 1, 1, device=v.device)]


@torch.no_grad()
def _start_at_unconditional(model: TCHIN, y: Tensor) -> None:
    """Step 0 = the unconditional Student-t of the fitting labels, so an unhelpful fit falls back to it."""
    for h in range(y.shape[1]):
        col = y[:, h][torch.isfinite(y[:, h])].double().cpu().numpy()
        s, nu = fit_residual_t(col)
        nu = min(max(nu, 2.1), NU_START_MAX)
        model.bias["s"][h] = float(np.log(s))
        model.raw_df[h] = float(np.log(np.expm1(nu - 2.0)))


def fit_tchin(X: np.ndarray, missing: np.ndarray, basis_rows: np.ndarray, Y: np.ndarray, Y_val: np.ndarray | None,
              layout: GroupLayout, params: dict, device: torch.device) -> TchinFit:
    """X [n, d] is one contiguous block (standardized, winsorized); only ``basis_rows`` fit the basis.

    ``Y`` [n, H] holds the fitting labels (NaN = masked), ``Y_val`` the search labels. Without ``Y_val`` the model
    runs exactly ``max_steps`` steps (refit with the step count chosen on the search segment). Forecast rows after
    the fitting rows may be part of X: they never enter the basis fit, the reference, the batches or the scaling.
    """
    tc, cc, lam = split_params(params)
    torch.manual_seed(tc.seed)
    rng = torch.Generator().manual_seed(tc.seed)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    mt = torch.as_tensor(missing, device=device)
    fit_rows = torch.as_tensor(np.asarray(basis_rows), device=device)
    basis, z = TemporalBasis.fit(Xt, mt, fit_rows, layout, tc.lookback, tc.q, tc.d_b)
    v = basis.day_values(Xt, mt) if cc.encoder == "tcn" else None

    full = np.arange(len(X)) >= tc.lookback - 1
    usable = Y[full]
    mean, std = np.nanmean(usable, axis=0), np.nanstd(usable, axis=0)
    std = np.where(std > 0, std, 1.0)

    def side(y):
        rows = np.flatnonzero(np.isfinite(y).any(axis=1) & full)
        return (torch.as_tensor(rows, device=device),
                torch.as_tensor((y[rows] - mean) / std, dtype=torch.float32, device=device))

    rows, yt = side(Y)
    ref = rows[torch.linspace(0, len(rows) - 1, min(N_REFERENCE, len(rows)), device=device).round().long()]
    model = TCHIN(basis, Y.shape[1], cc)
    _start_at_unconditional(model, yt)
    out = TchinFit(model, basis, z, v, ref, mean, std, 0, 0, False, [])
    return optimize(out, rows, yt, side(Y_val) if Y_val is not None else None, tc, lam, rng)


def optimize(out, rows: Tensor, yt: Tensor, val: tuple[Tensor, Tensor] | None, tc: TrainConfig, lam: Penalty,
             rng: torch.Generator):
    """AdamW on batches of ``rows`` (indices understood by ``out.inputs``) with labels ``yt``; early stopping on
    ``val`` = (rows, labels), or exactly ``max_steps`` steps without it. ``out`` is filled in and returned."""
    model, basis, device = out.model, out.basis, yt.device
    decay = [p for n, p in model.named_parameters() if not n.startswith(("bias", "raw_df"))]
    plain = [p for n, p in model.named_parameters() if n.startswith(("bias", "raw_df"))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc.weight_decay},
                             {"params": plain, "weight_decay": 0.0}], lr=tc.lr)
    weights = torch.ones(yt.shape[1], device=device)  # w_h fixed in advance: equal

    @torch.no_grad()
    def val_loss() -> float:  # pure NLL, no penalty
        return float(data_loss(val[1], model(*out.inputs(val[0])), weights) / len(weights))

    best, best_state, bad, step, at = float("inf"), None, 0, 0, 0
    order = torch.randperm(len(rows), generator=rng)
    if val is not None:  # step 0 is a candidate: the unconditional forecast
        best, best_state = val_loss(), copy.deepcopy(model.state_dict())
        out.val_curve.append(best)
    while step < tc.max_steps:
        if at >= len(order):
            order, at = torch.randperm(len(rows), generator=rng), 0
        pick = order[at : at + tc.batch_size].to(device)
        at += tc.batch_size
        opt.zero_grad(set_to_none=True)
        loss = data_loss(yt[pick], model(*out.inputs(rows[pick])), weights, tc.objective, tc.point_weight)
        (loss + total_penalty(model, basis, lam)).backward()
        opt.step()
        step += 1
        if val is not None and (step % tc.val_every == 0 or step == tc.max_steps):
            score = val_loss()
            out.val_curve.append(score)
            if score < best:
                best, out.best_step, bad = score, step, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= tc.patience:
                    break
    if val is not None:
        if not np.isfinite(best):
            raise RuntimeError("T-CHIN: no finite validation loss")
        model.load_state_dict(best_state)
    else:
        out.best_step = step
    out.steps_run, out.stopped_early = step, step < tc.max_steps
    return out
