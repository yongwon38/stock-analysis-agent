"""Past-only market regime encoder and signed lag-mixture gate.

# REQ: SPEC-§2.3-01~04, PAPER-§3.3-01~04

    g~_m(c^{-jk}) = tanh(b_m + sum_{v in context, v not masked by j,k} e_{v,m}) - mean over the fold reference

e_{v,m} is a projection of variable v's own z, so dropping a variable (or a path derived from it) from the
context is exact: its term is left out of the sum before the tanh. z at t only uses days <= t.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from src.tchin.model.encoder import BasisProjection
from src.tchin.model.temporal_basis import GroupLayout


def context_mask(layout: GroupLayout, atoms: list[tuple[int, ...]]) -> Tensor:
    """[n_atoms, n_context]: 1 where the context variable may be used by the atom's gate."""
    keep = torch.ones(len(atoms), len(layout.context))
    for i, atom in enumerate(atoms):
        drop = frozenset().union(*(layout.masked_by[j] for j in atom))
        for k, v in enumerate(layout.context):
            if v in drop:
                keep[i, k] = 0.0
    return keep


class RegimeGate(nn.Module):
    def __init__(self, layout: GroupLayout, column_group: Tensor, q: int, n_states: int,
                 atoms: list[tuple[int, ...]]):
        super().__init__()
        position = {g: k for k, g in enumerate(layout.context)}
        groups = column_group.tolist()
        cols = [i for i, g in enumerate(groups) if g in position]
        dev = column_group.device
        self.register_buffer("cols", torch.tensor(cols, device=dev), persistent=False)
        owner = torch.tensor([position[groups[i]] for i in cols], device=dev)
        self.encode = BasisProjection(owner, len(layout.context), q, n_states)
        self.bias = nn.Parameter(torch.zeros(n_states, device=dev))
        self.register_buffer("keep", context_mask(layout, atoms).to(dev), persistent=False)

    def raw(self, z: Tensor) -> Tensor:
        """[B, n_atoms, M], bounded in (-1, 1)."""
        e = self.encode(z[:, self.cols])
        return torch.tanh(self.bias + torch.einsum("bvm,av->bam", e, self.keep.to(e.dtype)))

    def forward(self, z: Tensor, z_ref: Tensor) -> Tensor:
        """Gate centered on the fold reference rows (SPEC-§2.3-02)."""
        return self.raw(z) - self.raw(z_ref).mean(0, keepdim=True)
