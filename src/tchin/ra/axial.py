"""Axial encoder (RA-SPEC §5.2, §6, §9). AxialBlock and SharedAxialEncoder follow the skeleton of §9."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class AxialBlock(nn.Module):
    """Pre-LN temporal/variable attention within one origin window.

    ``axes`` and ``alpha`` are the only additions to the skeleton: "T" (R2-T), "V" (R2-V), "TV" (R2-A), and the
    initial residual scale (0.1~0.5, or 1 as the control). A disabled axis is not created at all.
    """

    def __init__(self, d: int = 32, heads: int = 2, dropout: float = 0.1, expansion: int = 2,
                 axes: str = "TV", alpha: float = 0.2) -> None:
        super().__init__()
        if axes not in ("T", "V", "TV") or alpha <= 0:
            raise ValueError("axes must be T, V or TV; alpha 0 would block the first gradients")
        self.axes = axes
        self.nf = nn.LayerNorm(d)
        if "T" in axes:
            self.nt = nn.LayerNorm(d)
            self.at = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        if "V" in axes:
            self.nv = nn.LayerNorm(d)
            self.av = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d * expansion), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(d * expansion, d))
        self.scale = nn.Parameter(torch.full((3,), float(alpha)))

    @staticmethod
    def _attn(layer: nn.MultiheadAttention, x: Tensor, valid: Tensor) -> Tensor:
        """All-invalid rows: open a dummy key, then zero invalid query outputs."""
        padding = ~valid
        first = padding[:, :1] & valid.any(dim=1, keepdim=True)
        padding = torch.cat([first, padding[:, 1:]], dim=1)
        x = x.masked_fill(~valid.unsqueeze(-1), 0.0)
        out, _ = layer(x, x, x, key_padding_mask=padding, need_weights=False)
        return out.masked_fill(~valid.unsqueeze(-1), 0.0)

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        """x: [B,T,P,D]; valid: [B,T,P] boolean."""
        b, t, p, d = x.shape
        mask = valid.unsqueeze(-1)
        x = x.masked_fill(~mask, 0.0)
        if "T" in self.axes:
            z = self.nt(x).transpose(1, 2).reshape(b * p, t, d)
            m = valid.transpose(1, 2).reshape(b * p, t)
            z = self._attn(self.at, z, m).reshape(b, p, t, d).transpose(1, 2)
            x = (x + self.scale[0] * z).masked_fill(~mask, 0.0)
        if "V" in self.axes:
            z = self.nv(x).reshape(b * t, p, d)
            z = self._attn(self.av, z, valid.reshape(b * t, p)).reshape(b, t, p, d)
            x = (x + self.scale[1] * z).masked_fill(~mask, 0.0)
        return (x + self.scale[2] * self.ff(self.nf(x))).masked_fill(~mask, 0.0)


class SharedAxialEncoder(nn.Module):
    """Weight-tied iterations; no cross-batch attention."""

    def __init__(self, block: AxialBlock, steps: int = 1, anchor: float = 0.0) -> None:
        super().__init__()
        if steps < 1 or not 0.0 <= anchor < 1.0:
            raise ValueError("Invalid steps/anchor")
        self.block, self.steps, self.anchor = block, steps, anchor

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        h0 = x.masked_fill(~valid.unsqueeze(-1), 0.0)
        h = h0
        for _ in range(self.steps):  # sequential dependence: O(K)
            h = (1 - self.anchor) * self.block(h, valid) + self.anchor * h0
        return h


class UntiedAxialEncoder(nn.Module):
    """Same depth with separate weights: separates capacity from sharing (R3-Untied)."""

    def __init__(self, blocks: list[AxialBlock], anchor: float = 0.0) -> None:
        super().__init__()
        if not blocks or not 0.0 <= anchor < 1.0:
            raise ValueError("Invalid blocks/anchor")
        self.blocks, self.anchor = nn.ModuleList(blocks), anchor

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        h0 = x.masked_fill(~valid.unsqueeze(-1), 0.0)
        h = h0
        for block in self.blocks:
            h = (1 - self.anchor) * block(h, valid) + self.anchor * h0
        return h


class GroupTokenizer(nn.Module):
    """H0 = phi(X, M, A over the patch) + e_j + e_q; phi is shared, groups are padded to the same slots."""

    def __init__(self, slots: int, p: int, d: int, patches: tuple[tuple[int, int], ...]) -> None:
        """``patches``: (days per token, number of tokens), oldest first, e.g. ((5, 24),) or ((5, 23), (1, 5))."""
        super().__init__()
        self.phi = nn.ModuleList([nn.Linear(slots * days, d) for days, _ in patches])
        self.group = nn.Parameter(torch.randn(p, d) * 0.02)
        self.time = nn.Parameter(torch.randn(sum(n for _, n in patches), d) * 0.02)

    def forward(self, tokens: tuple[Tensor, ...]) -> Tensor:
        """Each entry: [B, T_i, p, slots * days] -> [B, T, p, d]."""
        h = torch.cat([f(x) for f, x in zip(self.phi, tokens, strict=True)], dim=1)
        return h + self.group + self.time[:, None, :]


def masked_pool(h: Tensor, valid: Tensor) -> Tensor:
    """Mean over the valid tokens of each origin; 0 if there is none."""
    w = valid.unsqueeze(-1).to(h.dtype)
    return (h * w).sum((1, 2)) / w.sum((1, 2)).clamp(min=1.0)
