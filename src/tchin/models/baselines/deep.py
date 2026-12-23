"""Batch-2 deep P0 baselines: neuralforecast networks on the shared L x D input window.

# REQ: SPEC-§8.2-01, PAPER-§7.1-08 (P0: same input, cutoff, period, horizon)

The network classes (architecture and forward pass) are neuralforecast's; windowing and the training loop are
ours. Every model receives the same window ``X[t-L+1 .. t]`` of the ``prepare_X`` matrix and nothing after t:

- tcn, timexer: Samsung return as the endogenous series, all other columns as historical exogenous inputs;
- itransformer: every column is one variate token; the Samsung variate's output is the forecast.

DLinear and PatchTST are deferred by the user (2026-12-23, DEVIATIONS.md SPEC-§8.2-01): they are
channel-independent, so only the Samsung column would reach the forecast without an added mixing layer.

One network forecasts all horizons jointly (one output per horizon). Labels are masked per horizon, so each
horizon trains on exactly the rows its own maturity / purge mask allows.
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

BATCH2: tuple[str, ...] = ("tcn", "itransformer", "timexer")
TRAIN_KEYS: tuple[str, ...] = ("lr", "batch_size", "max_steps", "val_every", "patience", "seed")


def resolve_device(allow_cpu: bool = False) -> torch.device:
    """CUDA, or RuntimeError. ``allow_cpu`` is for tests only (no silent CPU fallback)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError("CUDA is not available; batch-2 deep baselines run on GPU only")


def _library_network(name: str, n_out: int, lookback: int, n_features: int, exog: list[str], arch: dict):
    from neuralforecast import models as nf

    for noisy in ("lightning_fabric", "pytorch_lightning", "pytorch_lightning.utilities.rank_zero"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    common = {"h": n_out, "input_size": lookback, **arch}
    if name == "itransformer":
        return nf.iTransformer(n_series=n_features, **common)
    if name == "tcn":
        return nf.TCN(hist_exog_list=exog, **common)
    if name == "timexer":
        return nf.TimeXer(n_series=1, hist_exog_list=exog, **common)
    raise ValueError(f"unknown deep baseline {name!r}; expected one of {BATCH2}")


class WindowForecaster(nn.Module):
    """(B, L, D) window -> (B, H) forecasts, through the library network's own forward pass."""

    def __init__(self, name: str, n_out: int, lookback: int, n_features: int, target: int, arch: dict):
        super().__init__()
        self.name, self.n_out, self.target = name, n_out, int(target)
        others = [i for i in range(n_features) if i != self.target]
        self.register_buffer("others", torch.tensor(others, dtype=torch.long), persistent=False)
        self.net = _library_network(name, n_out, lookback, n_features, [f"x{i}" for i in others], arch)

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        b, _, d = w.shape
        y = w[:, :, self.target : self.target + 1]
        if self.name == "itransformer":
            return self.net({"insample_y": w, "futr_exog": None}).reshape(b, self.n_out, d)[:, :, self.target]
        x = w[:, :, self.others]
        batch = {"insample_y": y, "futr_exog": None, "stat_exog": None}
        # REQ: SPEC-§1.2-02 — historical exogenous only; futr_exog is never passed
        batch["hist_exog"] = x if self.name == "tcn" else x.permute(0, 2, 1).unsqueeze(-1)
        return self.net(batch).reshape(b, self.n_out)


def windows(X: torch.Tensor, rows: torch.Tensor, lookback: int) -> torch.Tensor:
    """(len(rows), L, D): rows t-L+1 .. t for each t. Rows must have a full window."""
    if int(rows.min()) < lookback - 1:
        raise ValueError("a row has fewer than L rows of history")
    offsets = torch.arange(-lookback + 1, 1, device=X.device)
    return X[rows[:, None] + offsets[None, :]]


def masked_mse(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean over horizons of each horizon's MSE on its non-NaN labels."""
    ok = torch.isfinite(y)
    se = torch.where(ok, pred - torch.where(ok, y, torch.zeros_like(y)), torch.zeros_like(y)) ** 2
    n = ok.sum(dim=0)
    return (se.sum(dim=0)[n > 0] / n[n > 0]).mean()


@dataclass
class FitResult:
    model: WindowForecaster
    y_mean: np.ndarray
    y_std: np.ndarray
    best_step: int
    steps_run: int
    stopped_early: bool


def predict(model: WindowForecaster, X: torch.Tensor, rows: torch.Tensor, lookback: int,
            batch: int = 256) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return torch.cat([model(windows(X, r, lookback)) for r in rows.split(batch)])


def fit_network(name: str, X: np.ndarray, Y: np.ndarray, Y_val: np.ndarray | None, *, target: int, lookback: int,
                arch: dict, lr: float, batch_size: int, max_steps: int, val_every: int = 50, patience: int = 5,
                seed: int = 0, device: torch.device | None = None) -> FitResult:
    """Train on rows with a finite label in ``Y`` (n, H); early-stop on ``Y_val`` rows when given.

    Labels are standardized per horizon with training-row mean/std only (SPEC-§1.2-06). Without ``Y_val`` the
    network runs exactly ``max_steps`` steps (refit with the step count chosen on the search segment).
    """
    device = device or resolve_device()
    torch.manual_seed(seed)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    mean, std = np.nanmean(Y, axis=0), np.nanstd(Y, axis=0)
    std = np.where(std > 0, std, 1.0)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)

    def side(y):
        rows = np.flatnonzero(np.isfinite(y).any(axis=1) & (np.arange(len(y)) >= lookback - 1))
        return (torch.as_tensor(rows, device=device),
                torch.as_tensor((y[rows] - mean) / std, dtype=torch.float32, device=device))

    rows, yt = side(Y)
    model = WindowForecaster(name, Y.shape[1], lookback, X.shape[1], target, arch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    val = side(Y_val) if Y_val is not None else None
    best, best_step, best_state, bad, step = float("inf"), 0, None, 0, 0
    order = torch.randperm(len(rows), generator=rng)
    at = 0
    while step < max_steps:
        if at >= len(order):
            order, at = torch.randperm(len(rows), generator=rng), 0
        pick = order[at : at + batch_size].to(device)
        at += batch_size
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = masked_mse(model(windows(Xt, rows[pick], lookback)), yt[pick])
        loss.backward()
        opt.step()
        step += 1
        if val is not None and (step % val_every == 0 or step == max_steps):
            score = float(masked_mse(predict(model, Xt, val[0], lookback), val[1]))
            if score < best:
                best, best_step, bad = score, step, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= patience:
                    break
    if val is not None:
        if best_state is None:
            raise RuntimeError(f"{name}: no finite validation loss")
        model.load_state_dict(best_state)
    return FitResult(model, mean, std, best_step or step, step, step < max_steps)


def forecast_block(fit: FitResult, X: np.ndarray, lookback: int, device: torch.device | None = None) -> np.ndarray:
    """(n, H) forecasts in label units for every row of the contiguous block X; NaN without a full window."""
    device = device or resolve_device()
    out = np.full((len(X), len(fit.y_mean)), np.nan)
    if len(X) >= lookback:
        rows = torch.arange(lookback - 1, len(X), device=device)
        z = predict(fit.model, torch.as_tensor(X, dtype=torch.float32, device=device), rows, lookback)
        out[lookback - 1 :] = fit.y_mean + fit.y_std * z.double().cpu().numpy()
    return out
