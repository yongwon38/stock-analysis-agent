"""Two repairs of the 60-day part of N6 on planted signals. Rules: configs/neural_fd_gl_chin_memory.yaml. ``python -m ...memory.run 1`` or ``2 B C``."""

import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from src.tchin.neural import train
from src.tchin.neural.dataset import Panel, sequences, split
from src.tchin.neural.model import Predictor

from ..training import run as tr

D = Path(__file__).parent
OUT = D / "artifacts"
R = yaml.safe_load(Path("configs/neural_fd_gl_chin_memory.yaml").read_text(encoding="utf8"))
NAMES = []  # the 36 variables, filled by setup()


class Attention(nn.Module):
    """Self-attention over the days of ONE variable; the network is shared, the variables are told apart by ``identity``. Reads the last day."""

    def __init__(self, d, length, width=16, heads=2, count=36):
        super().__init__()
        self.identity = nn.Parameter(torch.randn(count, width) * 0.02)
        self.place = nn.Parameter(torch.randn(length, width) * 0.5)
        self.strength = nn.Parameter(torch.full((count, 1), 3.0))
        self.input = nn.Linear(1, width)
        self.qkv = nn.Linear(width, 3 * width)
        self.mix = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, d)
        self.heads = heads

    def read(self, z, valid):
        n, t, w = z.shape
        q, k, v = self.qkv(self.norm(z)).reshape(n, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        a = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        z = z + self.mix(a.transpose(1, 2).reshape(n, t, w))
        z = z + self.mlp(z)
        # the last day gathers all days once more, now each of them knows the others
        q, k, v = self.qkv(self.norm(z)).reshape(n, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        a = nn.functional.scaled_dot_product_attention(q[:, :, -1:], k, v, attn_mask=valid[:, None, None, :])
        z = z[:, -1] + self.mix(a.transpose(1, 2).reshape(n, w))
        return self.out(z + self.mlp(z))

    def forward(self, x, mask):
        b, t, f = x.shape
        z = self.input(x.transpose(1, 2).unsqueeze(-1)) + self.identity[:, None] + self.place
        z, valid = z.reshape(b * f, t, -1), mask[:, None].expand(b, f, t).reshape(b * f, t)
        # the fast kernels take at most 65535 sequences at once
        h = torch.cat([self.read(p, m) for p, m in zip(z.split(32768), valid.split(32768), strict=True)])
        rho = self.strength.sigmoid()
        return rho * h.reshape(b, f, -1), rho.square().mean()


def build(variant):
    def make(name, c):
        net = Predictor(name, c)
        if variant == "B":
            net.history.limit = 1.0
            nn.init.constant_(net.history.strength, 3.0)
        if variant == "C":
            net.history = Attention(c["embedding"], c["lookback"])
        return net

    return make


def planted(z, seq, names):
    i = {n: j for j, n in enumerate(names)}
    r, x = seq[:, :, i["ret1"]], seq[:, :, i["shock_usd_krw"]]
    return {
        "one_day": r[:, -8],
        "same": r[:, -4] * r[:, -11],
        "cross": r[:, -4] * x[:, -6],
        "triple": z[:, i["sens_usd_krw"]] * z[:, i["shock_usd_krw"]] * z[:, i["gap5"]],
        "none": None,
    }


def setup():
    tr.save = lambda *a, **k: None
    u = tr.bounded_load()
    start, end = tr.ex.rd.bounds(u, R["window"])
    near = np.flatnonzero(u.day < end)
    parts = {k: np.searchsorted(near, v) for k, v in split(u, start, end, 1, u.zu).items()}
    parts["test"] = parts["test"][~u.samsung[near][parts["test"]]]
    x, stock, day = u.x[1][np.ix_(near, u.cols)], u.stock[near], u.day[near]
    p = Panel(x, np.zeros(len(near)), stock, day, tr.ex.DEVICE)
    p.scale(parts["refit"])
    seq = np.concatenate([sequences(p.z, p.stock, p.days, ix, 11)[0].cpu().numpy() for ix in torch.arange(len(near), device=p.x.device).split(50000)])
    NAMES[:] = [u.names[c] for c in u.cols]
    return p, parts, planted(p.z.cpu().numpy(), seq, NAMES), day


def main(stage, variants):
    OUT.mkdir(exist_ok=True)
    rule = R[f"stage{stage}"]
    p, parts, made, day = setup()
    rng = np.random.default_rng(rule["draw"])
    noise = np.sqrt(0.05) * rng.standard_normal(day.max() + 1)[day] + np.sqrt(0.95) * rng.standard_normal(len(day))
    table = D / f"stage{stage}.csv"
    rows = pd.read_csv(table).to_dict("records") if table.exists() else []
    for signal in rule["signals"]:
        s, y = made[signal], noise
        if s is not None:
            s = np.clip(s / s[parts["refit"]].std(), -5, 5)
            s = np.sqrt(R["rho"]) * (s - s[parts["refit"]].mean()) / s[parts["refit"]].std()
            y = s + np.sqrt(1 - R["rho"]) * noise
        p.y = torch.as_tensor(y, dtype=torch.float32, device=p.x.device)
        for v in variants:
            if any(r["variant"] == v and r["signal"] == signal for r in rows):
                continue
            path = OUT / f"{stage}_{signal}_{v}.pt"
            path.unlink(missing_ok=True)
            t = time.perf_counter()
            with patch.object(train, "Predictor", build(v)):
                f, info = train.fit("N6", p, parts, tr.BASE, path)
            row = dict(stage=stage, draw=rule["draw"], signal=signal, variant=v, size=np.mean(f**2), best_epoch=info["best_epoch"])
            if s is not None:
                true = s[parts["test"]]
                row.update(recovery=1 - np.mean((true - f) ** 2) / np.mean(true**2), corr=np.corrcoef(true, f)[0, 1])
            row["seconds"] = time.perf_counter() - t
            rows.append(row)
            print({k: round(float(x), 4) if isinstance(x, (float, np.floating)) else x for k, x in row.items()}, flush=True)
            pd.DataFrame(rows).to_csv(table, index=False, float_format="%.10g")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:] or list("ABC"))
