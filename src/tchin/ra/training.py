"""Mean objective and the trainer (RA-SPEC §8.1). Realized returns are the only targets.

E independent models of one shape (for example one per horizon) are trained side by side with torch.func.vmap:
separate parameters, minibatches, gradient clipping and early stopping, so the result is that of E separate fits.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.func import functional_call, grad, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.tchin.ra.chin import ModelConfig, RATchin
from src.tchin.ra.features import StageData
from src.tchin.ra.warmstart import start


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 1e-3
    batch: int = 32
    rho2: float = 1e-2     # rho_2 ||theta||^2, in the loss; theta = everything but beta
    rho_l: float = 1e-2    # rho_L ||beta||^2
    rho_e: float = 1e-3    # rho_E sum ||w_jk||, solved by a proximal step (exact zeros)
    rho_m: float = 0.0     # the same penalty on each group's main effect (user-approved, DEVIATIONS.md)
    rho_g: float = 0.0     # the same penalty on market-dependent slopes; comparison model only (gated_main.py)
    clip: float = 1.0
    loss: str = "mse"      # mse | huber (control)
    max_steps: int = 600
    eval_every: int = 25
    patience: int = 6      # evaluations without improvement
    seed: int = 0


# the memory-efficient kernel rejects a mask over 33 variables under vmap (stride not a multiple of 4)
KERNEL = SDPBackend.MATH
torch.backends.cuda.matmul.allow_tf32 = True  # 1.5x faster; validation MSE equal to 1e-4 on fold 16
torch.backends.mha.set_fastpath_enabled(False)  # the native eval path has no vmap rule


def _index_stream(rows: np.ndarray, steps: int, batch: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    need = steps * batch
    reps = [rng.permutation(rows) for _ in range(need // len(rows) + 1)]
    return np.concatenate(reps)[:need].reshape(steps, batch)


class Ensemble:
    """E stacked parameter sets of one architecture."""

    def __init__(self, cfg: ModelConfig, pairs: np.ndarray, triples: np.ndarray | None, seed: int, device: str):
        """pairs: [E, n_pairs, 2]."""
        self.cfg, self.device, self.e = cfg, device, len(pairs)
        torch.manual_seed(seed)
        self.net = RATchin(cfg, torch.as_tensor(pairs[0]),
                           None if triples is None else torch.as_tensor(triples[0])).to(device)
        self.params = {k: v.detach().expand(self.e, *v.shape).clone() for k, v in self.net.named_parameters()}
        self.buffers = {}
        if cfg.chin:
            self.buffers["pairs"] = torch.as_tensor(np.asarray(pairs), device=device).long()
            if triples is not None:
                self.buffers["triples"] = torch.as_tensor(np.asarray(triples), device=device).long()

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def _call(self, params, buffers, args):
        with sdpa_kernel(KERNEL):
            return functional_call(self.net, (params, buffers), args)

    @torch.no_grad()
    def predict(self, data: StageData, rows: np.ndarray, chunk: int = 256, params=None) -> tuple[np.ndarray, ...]:
        """(l, f) as [E, len(rows), n_out], in units of s_h."""
        self.net.eval()
        patches = self.cfg.patches if self.cfg.encoder != "none" else None
        ls, fs = [], []
        for part in np.array_split(rows, max(1, -(-len(rows) // chunk))):
            args = data.batch(torch.as_tensor(part, device=self.device), self.cfg.r, patches)
            lin, f = vmap(self._call, in_dims=(0, 0, None))(params or self.params, self.buffers, args)
            ls.append(lin)
            fs.append(f)
        return torch.cat(ls, 1).double().cpu().numpy(), torch.cat(fs, 1).double().cpu().numpy()


def fit(cfg: ModelConfig, tc: TrainConfig, data: StageData, target: np.ndarray, rows: list[np.ndarray],
        pairs: np.ndarray, val_rows: list[np.ndarray] | None = None, val_target: np.ndarray | None = None,
        steps: np.ndarray | None = None, triples: np.ndarray | None = None, weight: np.ndarray | None = None,
        device: str = "cuda", warm: list[int] | None = None) -> tuple[Ensemble, dict]:
    """target [E, n, n_out]: (y - m - fixed part) / s_h, NaN where the label is unusable (the mask m^y).

    With ``val_rows`` each member keeps the step with the lowest validation MSE. With ``steps`` (refit) each
    member stops at its own given step. ``warm`` (label length per member) starts from the lasso. Returns the ensemble and {"best_step", "val_mse", "seconds"}.
    """
    # REQ: RA-SPEC-§8.1
    if (val_rows is None) == (steps is None):
        raise ValueError("give either validation rows or fixed steps")
    t0 = time.perf_counter()
    ens = Ensemble(cfg, pairs, triples, tc.seed, device)
    e, n_out = ens.e, cfg.n_out
    total = tc.max_steps if steps is None else int(max(steps))
    y = torch.as_tensor(target, dtype=torch.float32, device=device)
    wh = torch.full((n_out,), 1.0 / n_out, device=device) if weight is None else torch.as_tensor(
        weight, dtype=torch.float32, device=device)
    if warm is not None and cfg.chin:
        start(ens.params, data.z.to(device), data.u[cfg.r].to(device), y, rows, ens.buffers["pairs"], warm)
    patches = cfg.patches if cfg.encoder != "none" else None
    stream = torch.as_tensor(np.stack([_index_stream(r, max(total, 1), tc.batch, tc.seed) for r in rows]),
                             device=device)  # the same day order for every member with the same rows

    def loss_fn(params, buffers, args, yb):
        lin, f = ens._call(params, buffers, args)
        ok = torch.isfinite(yb)
        r = torch.nan_to_num(yb) - lin - f
        el = r.square() if tc.loss == "mse" else 2 * torch.nn.functional.huber_loss(
            r, torch.zeros_like(r), reduction="none", delta=1.0)
        w = wh * ok
        loss = (el * w).sum() / w.sum().clamp(min=1e-12)
        if "beta" in params:
            loss = loss + tc.rho_l * params["beta"].square().sum()
        loss = loss + tc.rho2 * sum(v.square().sum() for k, v in params.items() if k != "beta")
        return loss

    step_grad = vmap(grad(loss_fn), in_dims=(0, 0, 0, 0), randomness="different")
    leaves = {k: v.requires_grad_(True) for k, v in ens.params.items()}
    # the L2 term is in the loss, so AdamW has nothing left to decay
    opt = torch.optim.AdamW(list(leaves.values()), lr=tc.lr, weight_decay=0.0)
    best = {k: v.detach().clone() for k, v in leaves.items()}
    best_step = np.zeros(e, dtype=int)

    def shrink_groups(c: torch.Tensor) -> None:
        """c: this step's clipping factor; the penalty is scaled with the gradient it balances.

        Group soft-threshold in the metric of the AdamW step, so the fixed point minimizes the penalized loss."""
        for k, rho in (("w", tc.rho_e), ("w3", tc.rho_e), ("main_lin", tc.rho_m),
                       ("main_quad", tc.rho_m), ("main_out", tc.rho_m), ("main_ctx", tc.rho_g)):
            if k in leaves and rho > 0:
                w, st = leaves[k], opt.state[leaves[k]]
                vhat = st["exp_avg_sq"] / (1 - 0.999 ** float(st["step"]))
                eta = c.reshape(-1, *[1] * (w.dim() - 1)) * tc.lr / (vhat.mean(-1, keepdim=True).sqrt() + 1e-8)
                with torch.no_grad():
                    norm = w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    w.mul_((1 - eta * rho / norm).clamp(min=0.0))

    def val_mse() -> np.ndarray:
        union = np.unique(np.concatenate(val_rows))
        lin, f = ens.predict(data, union, params={k: v.detach() for k, v in leaves.items()})
        out = np.empty(e)
        for i in range(e):
            at = np.searchsorted(union, val_rows[i])
            r = val_target[i, val_rows[i]] - lin[i, at] - f[i, at]
            m = np.nanmean(r ** 2, axis=0)
            out[i] = float(m @ wh.cpu().numpy() / wh.sum().item())
        return out

    def keep(mask: np.ndarray) -> None:
        m = torch.as_tensor(mask, device=device)
        for k, v in leaves.items():
            best[k] = torch.where(m.reshape(-1, *[1] * (v.dim() - 1)), v.detach(), best[k])

    def zero_mse(i: int) -> float:  # step 0 stands for "no correction"
        return float(np.nanmean(val_target[i, val_rows[i]] ** 2, axis=0) @ wh.cpu().numpy() / wh.sum().item())

    score = np.array([zero_mse(i) for i in range(e)]) if steps is None else np.full(e, np.nan)
    stale = np.zeros(e, dtype=int)
    done = 0
    for s in range(1, total + 1):
        ens.net.train()
        idx = stream[:, s - 1]
        args = data.batch(idx, cfg.r, patches)
        yb = torch.gather(y, 1, idx.unsqueeze(-1).expand(-1, -1, n_out))
        g = step_grad({k: v.detach() for k, v in leaves.items()}, ens.buffers, args, yb)
        norm = torch.stack([x.flatten(1).square().sum(1) for x in g.values()]).sum(0).sqrt()
        if not torch.isfinite(norm).all():
            raise FloatingPointError(f"non-finite gradient at step {s}")
        c = (tc.clip / (norm + 1e-6)).clamp(max=1.0)
        for k, v in leaves.items():
            v.grad = g[k] * c.reshape(-1, *[1] * (v.dim() - 1))
        opt.step()
        shrink_groups(c)
        done = s
        if steps is not None:
            hit = np.asarray(steps) == s
            if hit.any():
                keep(hit)
                best_step[hit] = s
        elif s % tc.eval_every == 0 or s == 1:  # step 1 is the starting point itself
            v = val_mse()
            live = stale < tc.patience
            better = live & (v < score)
            keep(better)
            score, best_step = np.where(better, v, score), np.where(better, s, best_step)
            stale = np.where(better, 0, stale + 1)
            if (stale >= tc.patience).all():
                break
    ens.params = {k: v.detach() for k, v in best.items()}
    return ens, {"best_step": best_step, "val_mse": score, "seconds": time.perf_counter() - t0, "steps_run": done}
