"""Exploratory, added after stage 1 failed: does the fixed lag basis of T-CHIN (SPEC-§2.1) find products of past days? Made-up signals only.

D: every variable gives today's value and 8 lag splines of its last 60 days (the basis of T-CHIN, without its value splines), each scaled to sd 1 over training batches.
   forecast = linear in the stock's own summaries + low-rank products (rank 8) of own x own and own x shock summaries. The rule of N3-B, with time inside the products.
smooth: mean return of days 5 to 19 ago x mean USD/KRW shock of the same days.
"""

import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.tchin.model.temporal_basis import lag_basis
from src.tchin.neural import train
from src.tchin.neural.dataset import sequences

from ..training import run as tr
from . import run as m

Q = 8


class LagProducts(nn.Module):
    name = "N6"  # the trainer then hands over 60 days

    def __init__(self, c):
        super().__init__()
        self.register_buffer("psi", lag_basis(c["lookback"], Q)[0].float())  # [60, Q], row 0 = today
        k = Q + 1
        self.norm = nn.BatchNorm1d(36 * k, affine=False, momentum=0.02)
        self.main = nn.Linear(24 * k, 1)
        self.project = nn.Parameter(torch.randn(36 * k, c["rank"]) * 0.05)
        self.head = nn.Linear(2 * c["rank"], 1, bias=False)
        self.own = 24 * k

    def forward(self, x, mask):
        with torch.autocast(x.device.type, enabled=False):
            past = torch.einsum("btf,tq->bfq", x.float(), self.psi.flip(0))
            u = self.norm(torch.cat([x[:, -1, :, None], past], 2).flatten(1))
            own, shock = u[:, : self.own], u[:, self.own :]
            a, b = own @ self.project[: self.own], shock @ self.project[self.own :]
            intra = (a.square() - own.square() @ self.project[: self.own].square()) / 2
            return (self.main(own) + self.head(torch.cat([intra, a * b], 1))).flatten(), x.new_zeros(())


def main():
    p, parts, made, day = m.setup()
    i = {n: j for j, n in enumerate(m.NAMES)}
    far = np.concatenate([sequences(p.z, p.stock, p.days, ix, 20)[0][:, :-5][:, :, [i["ret1"], i["shock_usd_krw"]]].mean(1).cpu().numpy()
                          for ix in torch.arange(len(day), device=p.x.device).split(50000)])
    made["smooth"] = far[:, 0] * far[:, 1]
    table = m.D / "lag_basis.csv"
    rows, rho = (pd.read_csv(table).to_dict("records") if table.exists() else []), m.R["rho"]
    jobs = [(0, q, "D") for q in ("one_day", "same", "cross", "triple", "none")] + [(d, "smooth", "DA") for d in (0, 1, 2)]
    for draw, signal, variants in jobs:
        variants = [v for v in variants if not any((r["draw"], r["signal"], r["variant"]) == (draw, signal, v) for r in rows)]
        rng = np.random.default_rng(draw)
        noise = np.sqrt(0.05) * rng.standard_normal(day.max() + 1)[day] + np.sqrt(0.95) * rng.standard_normal(len(day))
        s, y = made[signal], noise
        if s is not None:
            s = np.clip(s / s[parts["refit"]].std(), -5, 5)
            s = np.sqrt(rho) * (s - s[parts["refit"]].mean()) / s[parts["refit"]].std()
            y = s + np.sqrt(1 - rho) * noise
        p.y = torch.as_tensor(y, dtype=torch.float32, device=p.x.device)
        for v in variants:
            path = m.OUT / f"basis_{signal}_{v}.pt"
            path.unlink(missing_ok=True)
            t = time.perf_counter()
            with patch.object(train, "Predictor", (lambda name, c: LagProducts(c)) if v == "D" else m.build("A")):
                f, info = train.fit("N6", p, parts, tr.BASE, path)
            row = dict(draw=draw, signal=signal, variant=v, size=np.mean(f**2), best_epoch=info["best_epoch"])
            if s is not None:
                true = s[parts["test"]]
                row.update(recovery=1 - np.mean((true - f) ** 2) / np.mean(true**2), corr=np.corrcoef(true, f)[0, 1])
            row["seconds"] = time.perf_counter() - t
            rows.append(row)
            print({k: round(float(x), 4) if isinstance(x, (float, np.floating)) else x for k, x in row.items()}, flush=True)
            pd.DataFrame(rows).to_csv(table, index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
