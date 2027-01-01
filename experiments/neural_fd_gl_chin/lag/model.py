"""The lag-summary CHIN network of configs/neural_lag_chin.yaml."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from torch import nn

from src.tchin.model.temporal_basis import lag_basis
from src.tchin.neural import train
from src.tchin.neural.dataset import Panel, sequences

from ..training import run as tr

D = Path(__file__).parent
OUT = D / "artifacts"
R = yaml.safe_load(Path("configs/neural_lag_chin.yaml").read_text(encoding="utf8"))
Q, OWN, CLIP = 8, 24, 5.0


def summaries(x, psi):
    """[B, 36 * (1 + Q)] today's value and the lag splines of ``x`` [B, 60, 36], oldest day first."""
    past = torch.einsum("btf,tq->bfq", x.float(), psi.flip(0))
    return torch.cat([x[:, -1, :, None].float(), past], 2).flatten(1)


class LagCHIN(nn.Module):
    name = "N6"  # the trainer of phase 1 then hands over 60 days

    def __init__(self, c, mean, sd, l_main, l_product):
        super().__init__()
        self.register_buffer("psi", lag_basis(c["lookback"], Q)[0].float())
        self.register_buffer("mean", mean)
        self.register_buffer("sd", sd)
        self.own, r = OWN * (1 + Q), c["rank"]
        self.main = nn.Linear(self.own, 1)
        nn.init.zeros_(self.main.weight)
        nn.init.zeros_(self.main.bias)
        self.project = nn.Parameter(torch.randn(36 * (1 + Q), r) * 0.05)
        self.head = nn.Parameter(torch.randn(2 * r) * 0.05)
        self.l_main, self.l_product = l_main, l_product

    def forward(self, x, mask):
        with torch.autocast(x.device.type, enabled=False):
            u = ((summaries(x, self.psi) - self.mean) / self.sd).clamp(-CLIP, CLIP)
            own, shock, p, s = u[:, : self.own], u[:, self.own :], self.project[: self.own], self.project[self.own :]
            a = own @ p
            products = torch.cat([(a.square() - own.square() @ p.square()) / 2, a * (shock @ s)], 1)
            reg = self.l_main * self.main.weight.square().sum() + self.l_product * (self.project.square().sum() + self.head.square().sum())
            return self.main(own).flatten() + products @ self.head, reg


class RowsPanel(Panel):
    def scale(self, rows):
        super().scale(rows)
        self.rows = rows


def statistics(p, length):
    """Mean and sd of the summaries over training rows of the current phase only."""
    rows = np.sort(np.random.default_rng(0).choice(p.rows, min(50000, len(p.rows)), replace=False))
    psi = lag_basis(length, Q)[0].float().to(p.x.device)
    u = torch.cat([summaries(sequences(p.z, p.stock, p.days, torch.as_tensor(r, device=p.x.device), length)[0], psi)
                   for r in np.array_split(rows, 25)]).double()
    sd = u.std(0)
    return u.mean(0).float(), torch.where(sd > 1e-6, sd, torch.inf).float()


def fit(p, parts, path, l_main, l_product):
    with patch.object(train, "Predictor", lambda name, c: LagCHIN(c, *statistics(p, c["lookback"]), l_main, l_product)):
        return train.fit("N6", p, parts, tr.BASE, path)
