"""One T-CHIN fit on one contiguous block: fold-fitted basis, AdamW, early stopping on the search segment.

# REQ: SPEC-§9-02 (AdamW, B = 32~128, L = 120, q = 8, R = 8), SPEC-§1.2-06, SPEC-§8.1-02, SPEC-§5-03
# REQ: DEVIATIONS.md SPEC-§8.2-11 (one seed)

Labels are standardized per horizon with the fitting rows' mean and std; loc and scale are mapped back, so the
reported Student-t is in log-return units.

One training run, but each horizon keeps the parameters of its own best step (``best_step`` has one entry per
horizon): long horizons overfit at other steps than short ones, and one common step stops some of them too early.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import Tensor

from src.tchin.model.heads import StudentT
from src.tchin.model.interactions import TCHIN, CoreConfig
from src.tchin.model.temporal_basis import GroupLayout, TemporalBasis
from src.tchin.models.baselines.base import fit_residual_t
from src.tchin.train.losses import Penalty, data_loss, masked_horizon_means, student_t_nll, total_penalty, weighted_mse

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
    best_step: list[int]        # per horizon
    steps_run: int
    stopped_early: list[bool]   # per horizon
    val_curve: list[list[float]]  # per check, per horizon
    states: dict[int, dict]     # parameters at each step named in best_step
    base: StudentT | None = None  # hybrid: the base forecast of every block row, in standardized units

    def inputs(self, rows: Tensor) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        z_ref = self.z[self.ref_rows] if len(self.model.gates) else None
        return (self.z[rows], z_ref, *(_day_windows(self.v, r, self.basis.lookback)
                                       for r in (rows, self.ref_rows)))

    @torch.no_grad()
    def forecast(self, batch: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(loc [n, H], scale [n, H], df [H]) in label units; NaN on rows without a full window.

        Hybrid: loc is the correction delta_mu alone; scale and df are unused."""
        self.model.eval()
        n, first = len(self.z), self.basis.lookback - 1
        loc = np.full((n, len(self.y_mean)), np.nan)
        scale = loc.copy()
        a, b, df = horizon_forecast(self, torch.arange(first, n, device=self.z.device), batch)
        loc[first:], scale[first:] = self.y_mean + self.y_std * a, self.y_std * b
        return loc, scale, df


@torch.no_grad()
def horizon_forecast(out, rows: Tensor, batch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(loc [n, H], scale [n, H], df [H]) in standardized units, each horizon from its own parameters."""
    n_h = len(out.best_step)
    loc, scale, df = np.empty((len(rows), n_h)), np.empty((len(rows), n_h)), np.empty(n_h)
    for step, state in out.states.items():
        hs = [h for h, s in enumerate(out.best_step) if s == step]
        out.model.load_state_dict(state)
        parts = [out.model(*out.inputs(r)) for r in rows.split(batch)]
        loc[:, hs] = torch.cat([d.loc[:, hs] for d in parts]).double().cpu().numpy()
        scale[:, hs] = torch.cat([d.scale[:, hs] for d in parts]).double().cpu().numpy()
        df[hs] = parts[0].df[hs].double().cpu().numpy()
    return loc, scale, df


def _forecast(out, rows: Tensor) -> StudentT:
    """The distribution that is trained: T-CHIN's own, or the base's with its location corrected (lambda = 1)."""
    # REQ: SPEC-§7-10
    d, base = out.model(*out.inputs(rows)), getattr(out, "base", None)
    if base is None:
        return d
    return StudentT(base.loc[rows] + d.loc, base.log_scale[rows], base.df[rows])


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
              layout: GroupLayout, params: dict, device: torch.device, steps: list[int] | None = None,
              base: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None) -> TchinFit:
    """X [n, d] is one contiguous block (standardized, winsorized); only ``basis_rows`` fit the basis.

    ``Y`` [n, H] holds the fitting labels (NaN = masked), ``Y_val`` the search labels. Without ``Y_val`` the model
    is trained for ``steps`` (refit: one count per horizon, chosen on the search segment; default ``max_steps``). Forecast rows after
    the fitting rows may be part of X: they never enter the basis fit, the reference, the batches or the scaling.
    ``base`` = (loc, scale, df), each [n, H]: T-CHIN learns a correction of this location (hybrid). Labels must be
    masked where the base has no forecast.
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
    if base is not None:
        mean = np.zeros_like(mean)  # the base already carries the level
        for labels in (Y, Y_val):
            if labels is not None and not all(np.isfinite(b[np.isfinite(labels)]).all() for b in base):
                raise ValueError("a labelled row has no base forecast")

    def side(y):
        rows = np.flatnonzero(np.isfinite(y).any(axis=1) & full)
        return (torch.as_tensor(rows, device=device),
                torch.as_tensor((y[rows] - mean) / std, dtype=torch.float32, device=device))

    rows, yt = side(Y)
    ref = rows[torch.linspace(0, len(rows) - 1, min(N_REFERENCE, len(rows)), device=device).round().long()]
    model = TCHIN(basis, Y.shape[1], cc)
    out = TchinFit(model, basis, z, v, ref, mean, std, [], 0, [], [], {})
    if base is None:
        _start_at_unconditional(model, yt)
    else:  # step 0 is the base itself: every T-CHIN coefficient starts at 0
        out.base = StudentT(*(torch.as_tensor(b, dtype=torch.float32, device=device)
                              for b in (base[0] / std, np.log(base[1] / std), base[2])))
    return optimize(out, rows, yt, side(Y_val) if Y_val is not None else None, tc, lam, rng, steps)


def optimize(out, rows: Tensor, yt: Tensor, val: tuple[Tensor, Tensor] | None, tc: TrainConfig, lam: Penalty,
             rng: torch.Generator, steps: list[int] | None = None,
             row_weight: tuple[Tensor, Tensor | None] | None = None):
    """AdamW on batches of ``rows`` (indices understood by ``out.inputs``) with labels ``yt``. With ``val`` =
    (rows, labels) each horizon stops on its own NLL; without it horizon h takes the parameters after ``steps[h]``
    steps. ``out`` is filled in and returned. ``row_weight`` = weights [n, H] of the fitting and the search labels, for the
    objective "mse", which also stops on that weighted error."""
    model, basis, device, n_h = out.model, out.basis, yt.device, yt.shape[1]
    decay = [p for n, p in model.named_parameters() if not n.startswith(("bias", "raw_df"))]
    plain = [p for n, p in model.named_parameters() if n.startswith(("bias", "raw_df"))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc.weight_decay},
                             {"params": plain, "weight_decay": 0.0}], lr=tc.lr)
    weights = torch.ones(n_h, device=device)  # w_h fixed in advance: equal
    if val is None:
        out.best_step = list(steps) if steps is not None else [tc.max_steps] * n_h
        last = max(out.best_step)
    else:
        out.best_step, last = [0] * n_h, tc.max_steps
    best, bad = [float("inf")] * n_h, [0] * n_h

    def check(step: int) -> None:
        """Keep the parameters if this is a step that some horizon uses; drop those no horizon uses any more."""
        if val is not None:
            with torch.no_grad():  # pure NLL, no penalty
                ok = torch.isfinite(val[1])
                d = _forecast(out, val[0])
                if tc.objective == "mse":
                    score = weighted_mse(val[1], d.loc, torch.ones_like(val[1]) if row_weight is None else row_weight[1]).tolist()
                else:
                    nll = student_t_nll(torch.where(ok, val[1], torch.zeros_like(val[1])), d)
                    score = masked_horizon_means(nll, ok).tolist()
            out.val_curve.append(score)
            for h in range(n_h):
                if bad[h] >= tc.patience:
                    continue  # this horizon has stopped
                if score[h] < best[h]:
                    best[h], out.best_step[h], bad[h] = score[h], step, 0
                else:
                    bad[h] += 1
        if step in out.best_step:
            out.states[step] = copy.deepcopy(model.state_dict())
        if val is not None:
            out.states = {s: v for s, v in out.states.items() if s in out.best_step}

    step, at = 0, 0
    order = torch.randperm(len(rows), generator=rng)
    check(0)  # step 0 is a candidate: the unconditional forecast
    while step < last and (val is None or min(bad) < tc.patience):
        if at >= len(order):
            order, at = torch.randperm(len(rows), generator=rng), 0
        pick = order[at : at + tc.batch_size].to(device)
        at += tc.batch_size
        opt.zero_grad(set_to_none=True)
        loss = data_loss(yt[pick], _forecast(out, rows[pick]), weights, tc.objective, tc.point_weight,
                         None if row_weight is None else row_weight[0][pick])
        (loss + total_penalty(model, basis, lam)).backward()
        opt.step()
        step += 1
        if val is None or step % tc.val_every == 0 or step == last:
            check(step)
    if val is not None and not np.isfinite(best).all():
        raise RuntimeError("T-CHIN: no finite validation loss")
    out.steps_run = step
    out.stopped_early = [b >= tc.patience for b in bad] if val is not None else [s < tc.max_steps for s in out.best_step]
    return out
