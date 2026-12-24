"""Comparison model, not the paper's: main effects that also depend on the market state (DEVIATIONS.md, RA-SPEC-§7-06).

    a_j(u_j, c) = a_j(u_j) + sum_k tanh(c_k) d_jk' u_j,     c = the market summary the pair gate already reads

The paper formula (chin.py) gates the pairs only, so one variable whose effect changes sign with the market cannot be
expressed there. The change is added to the slope, not multiplied: g(c) * a_j(u_j) has no gradient when the average
effect of the variable is zero, which is exactly the case of a sign reversal. Only the lag-linear part is gated.

    python -m src.tchin.ra.gated_main          # how much of the planted sign reversal this form can express at all
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from src.tchin.ra.chin import ModelConfig, RATchin


class GatedMainRATchin(RATchin):
    """The paper model plus ``main_ctx`` [out, p, K, R]. At main_ctx = 0 the forecasts are those of the paper model."""

    def __init__(self, cfg: ModelConfig, pairs: Tensor, triples: Tensor | None = None) -> None:
        super().__init__(cfg, pairs, triples)
        # zeros: no random draw, so every other parameter starts where the paper model starts
        self.main_ctx = nn.Parameter(torch.zeros(cfg.n_out, cfg.p, cfg.n_market, cfg.r))

    def terms(self, z, u, market, tokens=None, valid=None) -> dict[str, Tensor]:
        out = super().terms(z, u, market, tokens, valid)
        out["main_gated"] = torch.einsum("bjr,bk,hjkr->bhj", u, torch.tanh(market), self.main_ctx)
        out["main"] = out["main"] + out["main_gated"]  # part of the main effect: the ledger stays complete
        return out


def noise_level(n: int, p: int, k: int, r: int) -> float:
    """Group penalty at which the gradient of pure unit noise is rarely larger: p * k groups of r coefficients.

    2 (sqrt(r) + sqrt(2 log(p k))) / sqrt(n); fixed before any result of this model was seen."""
    return 2 * (math.sqrt(r) + math.sqrt(2 * math.log(p * k))) / math.sqrt(n)


def ceiling(u: np.ndarray, market: np.ndarray, s: np.ndarray, fit: np.ndarray, hold: np.ndarray) -> dict[str, float]:
    """Recovery of the noise-free signal by least squares on one variable: slope only, and slope x market state."""
    x = {"plain": u, "gated": np.hstack([u, (u[:, None, :] * np.tanh(market)[:, :, None]).reshape(len(u), -1)])}
    out = {}
    for name, a in x.items():
        a = np.column_stack([np.ones(len(a)), a])
        b, *_ = np.linalg.lstsq(a[fit], s[fit], rcond=None)
        out[name] = float(1 - ((s[hold] - a[hold] @ b) ** 2).sum() / (s[hold] ** 2).sum())
    return out


def main() -> int:
    from src.tchin.ra import run as rr
    from src.tchin.ra.synthetic import make_tasks, signals

    cfg = rr.load_config()
    ctx = rr.context(cfg)
    inp = rr.make_inputs(ctx, cfg)
    s, j = signals(inp)["regime_sign"].to_numpy(), inp.layout.names.index("samsung")
    tasks = [t for t in make_tasks(inp, cfg)[0] if t.key in ("null|0", "regime_sign|0.03")]
    names = [inp.layout.names[i] for i in inp.layout.context] + ["vix_level", "samsung_rv20"]
    print("market summary:", [inp.layout.names[i] for i in inp.layout.context], "+ VIX level, Samsung 20-day volatility")
    for k in cfg["synthetic"]["folds"]:
        a, _, _, end = rr.bounds(ctx.folds[k], cfg)
        d = inp.stage(a, rs=(4,))
        got = ceiling(d.u[4][:, j].double().cpu().numpy(), d.market.double().cpu().numpy(), s,
                      np.arange(cfg["lookback"] - 1, a), np.arange(a, end))
        print(f"fold {k}: plain {got['plain']:.3f}, gated {got['gated']:.3f}")
        seg = rr.segment(tasks, a, cfg)  # size of every group's gradient at zero, against the penalty
        for i, t in enumerate(tasks):
            r = seg.rows[i]
            y, m = seg.target[i, r] - seg.target[i, r].mean(), np.tanh(d.market.cpu().numpy()[r])
            size = np.linalg.norm(2 * np.einsum("b,bjr,bk->jkr", y, d.u[4].cpu().numpy()[r], m) / len(r), axis=-1)
            top = np.unravel_index(size.argmax(), size.shape)
            print(f"  {t.key}: largest {size.max():.3f} ({inp.layout.names[top[0]]} x {names[top[1]]}), "
                  f"samsung x vix_level {size[j, -2]:.3f}, penalty {noise_level(len(r), inp.p, len(names), 4):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
