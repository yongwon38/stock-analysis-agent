"""Per-variable encoders giving u[t, j, r]; no encoder mixes variables.

# REQ: SPEC-§2.1-02, SPEC-§2.1-05, SPEC-§2.1-06, PAPER-§3.1-03, PAPER-§3.1-04, SPEC-§9-02 (shallow TCN control)
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class BasisProjection(nn.Module):
    """u[t,j,r] = sum_{a,b} W[j,r,a,b] z[t,j,a,b]. Exact lag decomposition."""

    exact_lag_terms = True

    def __init__(self, column_group: Tensor, p: int, q: int, rank: int):
        super().__init__()
        self.p = p
        self.register_buffer("column_group", column_group, persistent=False)
        size = torch.bincount(column_group, minlength=p)[column_group].float()
        self.W = nn.Parameter(torch.randn(len(column_group), q, rank, device=column_group.device)
                              / (size * q).sqrt()[:, None, None])

    def forward(self, z: Tensor) -> Tensor:
        per_col = torch.einsum("bca,car->bcr", z, self.W)
        out = torch.zeros(z.shape[0], self.p, per_col.shape[-1], device=z.device, dtype=per_col.dtype)
        return out.index_add(1, self.column_group, per_col)


class VariableTCN(nn.Module):
    """Expressiveness control: one shallow causal TCN per variable (grouped convolutions, no mixing).

    Its gradients are not exact lag contributions, so ``exact_lag_terms`` is False (SPEC-§2.1-06).
    """

    exact_lag_terms = False

    def __init__(self, column_group: Tensor, p: int, rank: int, width: int = 8, layers: int = 3, kernel: int = 3):
        super().__init__()
        self.p, self.kernel = p, kernel
        slot, seen = [], [0] * p
        for g in column_group.tolist():
            slot.append(seen[g])
            seen[g] += 1
        self.cmax = max(seen)
        self.register_buffer("index", column_group * self.cmax + torch.tensor(slot, device=column_group.device),
                             persistent=False)
        dims = [self.cmax, *[width] * layers]
        self.convs = nn.ModuleList(nn.Conv1d(p * a, p * b, kernel, groups=p, dilation=2**i)
                                   for i, (a, b) in enumerate(zip(dims[:-1], dims[1:], strict=True)))
        self.out = nn.Conv1d(p * width, p * rank, 1, groups=p)

    def forward(self, v: Tensor) -> Tensor:
        """v [B, L, C] day basis (oldest first) -> u [B, p, R] at the last day."""
        x = torch.zeros(v.shape[0], self.p * self.cmax, v.shape[1], device=v.device, dtype=v.dtype)
        x = x.index_copy(1, self.index, v.transpose(1, 2))
        for i, conv in enumerate(self.convs):
            x = nn.functional.gelu(conv(nn.functional.pad(x, ((self.kernel - 1) * 2**i, 0))))
        return self.out(x[:, :, -1:]).reshape(v.shape[0], self.p, -1)
