import torch
from torch import nn


class Temporal(nn.Module):
    """Shared dilated convolutions, reading only the final causal output."""

    def __init__(self, d, limit):
        super().__init__()
        self.identity = nn.Parameter(torch.randn(36, d) * 0.02)
        self.strength = nn.Parameter(torch.full((36, 1), -3.0))
        self.limit = limit
        self.input = nn.Conv1d(1, d, 1)
        self.layers = nn.ModuleList(nn.Conv1d(d, d, 3, dilation=k) for k in (1, 2, 4, 8, 16))

    def forward(self, x, mask):
        b, t, f = x.shape
        valid = mask[:, None, None, :].expand(b, f, 1, t).reshape(b * f, 1, t)
        z = self.input(x.transpose(1, 2).reshape(b * f, 1, t))
        z = (z + self.identity.repeat(b, 1).unsqueeze(-1)) * valid
        for layer in self.layers:
            padded = nn.functional.pad(z, (2 * layer.dilation[0], 0))
            z = (z + nn.functional.silu(layer(padded))) * valid
        rho = self.limit * self.strength.sigmoid()
        return rho * z[:, :, -1].reshape(b, f, -1), rho.square().mean()
