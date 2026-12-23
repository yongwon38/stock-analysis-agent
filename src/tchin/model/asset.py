"""Asset and sector embedding e_a: learned deviations of the bias and of the main effects from the pooled model.

# REQ: SPEC-§7-01 (F_theta(X_{a,t}, e_a, h): asset/sector embedding or learned conditional deviation), SPEC-§7-05

    e_a = asset vector + sector vector (an asset that was not trained on has only the sector vector)
    eta[d,h] += e_a . B[d,h] + sum_j sum_r (e_a . G[d,j,r]) u[d,j,r]

B and G start at 0, so an untrained model is the pooled model. The addends stay separate entries of the ledger.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class AssetDeviation(nn.Module):
    def __init__(self, n_assets: int, n_sectors: int, dim: int, heads: tuple[str, ...], p: int, n_horizons: int,
                 rank: int, device):
        super().__init__()
        self.asset = nn.Parameter(torch.randn(n_assets, dim, device=device) / dim**0.5)
        self.sector = nn.Parameter(torch.randn(n_sectors, dim, device=device) / dim**0.5)
        self.bias = nn.ParameterDict({d: nn.Parameter(torch.zeros(dim, n_horizons, device=device)) for d in heads})
        self.slope = nn.ParameterDict({d: nn.Parameter(torch.zeros(dim, p, rank, device=device)) for d in heads})

    def embed(self, asset: Tensor, sector: Tensor) -> Tensor:
        """asset < 0 marks an unseen asset."""
        known = (asset >= 0).to(self.asset.dtype).unsqueeze(-1)
        return self.sector[sector] + known * self.asset[asset.clamp(min=0)]

    def forward(self, head: str, u: Tensor, asset: Tensor, sector: Tensor) -> Tensor:
        """[B, 1 + p, H]: the bias deviation, then one main-effect deviation per variable group."""
        e = self.embed(asset, sector)
        bias = (e @ self.bias[head]).unsqueeze(1)
        slope = torch.einsum("bk,kjr,bjr->bj", e, self.slope[head], u)
        return torch.cat([bias, slope.unsqueeze(-1).expand(-1, -1, bias.shape[-1])], dim=1)

    def omega_a(self) -> Tensor:
        return sum(p.square().sum() for d in (self.bias, self.slope) for p in d.values())
