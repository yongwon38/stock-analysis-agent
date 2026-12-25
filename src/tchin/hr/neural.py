"""Small heads trained on the lower stage's realized residual (HR-SPEC §4.1, §5.3, §11.2).

    nam      sum_j out_j . tanh(W_j u_j + b_j)                                additive main effects, width 4 or 8
    lowrank  sum_jk sum_r w_jk,r (v_j,r . u_j)(v_k,r . u_k)                   learned lag projections, rank 2 or 4
    gated    tanh(g_jk(c)) x the lowrank term                                 contextual gate

E models (series x settings) are trained side by side with their own parameters and early stopping. No teacher output
is ever a target.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


LOG: list[dict] = []  # one entry per group of networks trained together


def init(kind: str, e: int, p: int, r: int, width: int, pairs: Tensor | None, k: int, seed: int, dev: str) -> dict[str, Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    draw = lambda *s: torch.randn(*s, generator=g).expand(e, *s).clone().to(dev)  # noqa: E731
    if kind == "nam":
        q = {"w": draw(p, width), "b": draw(p, width), "out": 0.01 * draw(p, width)}
    else:
        q = {"v": draw(p, r, width) / r ** 0.5, "wp": 0.05 * draw(len(pairs), width)}
        if kind == "gated":
            q |= {"g": 0.01 * draw(len(pairs), k), "g0": torch.ones(e, len(pairs), device=dev)}
    return {a: b.requires_grad_(True) for a, b in q.items()}


def forward(kind: str, q: dict[str, Tensor], u: Tensor, c: Tensor, pairs: Tensor | None, drop: float = 0.0) -> Tensor:
    """u [E, B, p] (nam) or [E, B, p, R]; returns the terms [E, B, terms]."""
    if kind == "nam":
        a = torch.tanh(u.unsqueeze(-1) * q["w"][:, None] + q["b"][:, None]) - torch.tanh(q["b"][:, None])
        return (torch.nn.functional.dropout(a, drop, drop > 0) * q["out"][:, None]).sum(-1)
    s = torch.einsum("ebpr,eprq->ebpq", u, q["v"])
    t = (torch.nn.functional.dropout(s[:, :, pairs[:, 0]] * s[:, :, pairs[:, 1]], drop, drop > 0) * q["wp"][:, None]).sum(-1)
    if kind == "gated":
        t = t * torch.tanh(torch.einsum("ebk,eqk->ebq", c, q["g"]) + q["g0"][:, None])
    return t


def fit_predict(kind: str, u: np.ndarray, c: np.ndarray, target: np.ndarray, rows: np.ndarray, stop_from: int, h: int,
                out_rows: np.ndarray, width: int, l2: list[float], nc: dict, seed: int, pairs: np.ndarray | None = None,
                device: str = "cuda") -> np.ndarray:
    """[len(l2), e, len(out_rows)] for target [e, n]; all series share ``rows``.

    Rows from ``stop_from`` on are used for early stopping only; labels that reach it are purged from the fit.
    """
    # REQ: HR-SPEC-§6.2 (early stopping inside the training rows)
    tr, va = rows[rows + h < stop_from], rows[rows >= stop_from]
    dev = device if torch.cuda.is_available() else "cpu"
    n_l, n_e = len(l2), len(target)
    e = n_l * n_e
    to = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)  # noqa: E731
    U, C, y = to(u), to(c), to(np.nan_to_num(target)).repeat(n_l, 1)
    pen = to(np.repeat(l2, n_e))
    pt = None if pairs is None else torch.as_tensor(pairs, device=dev)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    q = init(kind, e, u.shape[1], u.shape[2] if u.ndim == 3 else 1, width, pt, C.shape[1], seed, dev)
    opt = torch.optim.AdamW(list(q.values()), lr=nc["lr"], weight_decay=0.0)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tv, trt = torch.as_tensor(va, device=dev), torch.as_tensor(tr, device=dev)
    wide = lambda x: x.unsqueeze(0).expand(e, *x.shape)  # noqa: E731

    def predict(at: Tensor) -> Tensor:
        with torch.no_grad():
            return torch.cat([forward(kind, q, wide(U[b]), wide(C[b]), pt).sum(-1) for b in at.split(1024)], 1)

    best = {k: v.detach().clone() * 0 for k, v in q.items()}  # step 0: no correction
    center = torch.zeros(e, device=dev)
    score, stale = (y[:, tv] ** 2).mean(1), torch.zeros(e, device=dev)
    order = np.concatenate([rng.permutation(tr) for _ in range(nc["max_steps"] * nc["batch"] // len(tr) + 1)])
    for s in range(1, nc["max_steps"] + 1):
        b = torch.as_tensor(order[(s - 1) * nc["batch"]: s * nc["batch"]], device=dev)
        f = forward(kind, q, wide(U[b]), wide(C[b]), pt, nc["dropout"]).sum(-1)
        size = sum(v.square().flatten(1).sum(1) for k, v in q.items() if k in ("out", "wp", "v", "g"))
        loss = ((y[:, b] - f).square().mean(1) + pen * size).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s % nc["eval_every"] == 0:
            mean = predict(trt).mean(1)
            m = (y[:, tv] - predict(tv) + mean[:, None]).square().mean(1)
            hit = (m < score) & (stale < nc["patience"])
            for k, v in q.items():
                best[k] = torch.where(hit.reshape(-1, *[1] * (v.dim() - 1)), v.detach(), best[k])
            center, score = torch.where(hit, mean, center), torch.where(hit, m, score)
            stale = torch.where(hit, 0, stale + 1)
            if bool((stale >= nc["patience"]).all()):
                break
    # REQ: HR-SPEC-§11.2 (epochs, peak VRAM)
    LOG.append({"kind": kind, "width": width, "models": e, "rows": len(tr), "steps": s, "epochs": s * nc["batch"] / len(tr),
                "parameters": sum(v[0].numel() for v in q.values()),
                "peak_vram_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if dev == "cuda" else 0.0})
    q = best
    return (predict(torch.as_tensor(out_rows, device=dev)) - center[:, None]).double().cpu().numpy().reshape(n_l, n_e, -1)
