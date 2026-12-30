import torch
from torch import nn

from .config import MODELS, TEMPORAL
from .encoder import Temporal
from .gate import Gate
from .interaction import aggregate


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, x):
        return x + self.net(x)


class Predictor(nn.Module):
    """One horizon. Returns standardized prediction and scalar regularizer."""

    def __init__(self, name, c):
        super().__init__()
        if name not in MODELS[2:]:
            raise ValueError(name)
        self.name = name
        self.c = c
        d, r, w = c["embedding"], c["rank"], c["hidden"]
        if name == "N1":
            self.head = nn.Linear(24, 1)
            return
        if name == "MLP":
            self.head = nn.Sequential(
                nn.Linear(36, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 1)
            )
            return
        count = 24 if name == "N2" else 36
        self.scale = nn.Parameter(torch.randn(count, d) * 0.2)
        if name != "N3-A":
            self.bias = nn.Parameter(torch.zeros(count, d))
        self.main = nn.Linear(24 * d, 1)
        if name == "N2":
            return
        self.project = nn.Parameter(torch.randn(36, d, r) / d**0.5)
        if name in TEMPORAL:
            self.history = Temporal(d, c["rho_max"])
        if name in ("N5", "N6", "N7"):
            self.gate = Gate(c["context"], c["eta"])
        self.deep = name in ("N4", "N5", "N6", "N7")
        self.head = (
            nn.Sequential(
                nn.Linear(24 + 2 * r, w),
                *(Residual(w) for _ in range(c["blocks"])),
                nn.Linear(w, 1),
            )
            if self.deep
            else nn.Linear(2 * r, 1, bias=False)
        )

    def forward(self, x, mask):
        now = x[:, -1]
        reg = x.new_zeros(())
        if self.name in ("N1", "MLP"):
            return self.head(now[:, :24] if self.name == "N1" else now).flatten(), reg
        z = now[:, : len(self.scale), None] * self.scale
        if self.name != "N3-A":
            # Center at zero so a bias alone cannot stand in for a stock signal.
            act = nn.functional.silu
            z = act(z + self.bias) - act(self.bias)
        if hasattr(self, "history"):
            hist, cost = self.history(x, mask)
            z = z + hist
            reg = reg + self.c["history_penalty"] * cost
        main = self.main(z[:, :24].flatten(1)).flatten()
        if self.name == "N2":
            return main, reg
        if hasattr(self, "gate"):
            a = self.gate(now)
            z = z * a.unsqueeze(-1)
            reg = reg + self.c["gate_penalty"] * (a - 1).square().mean()
        interactions = aggregate(torch.einsum("bfd,fdr->bfr", z, self.project))
        features = torch.cat((now[:, :24], interactions), 1) if self.deep else interactions
        return main + self.head(features).flatten(), reg
