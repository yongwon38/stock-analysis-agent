"""Exploratory, added after the real scores: can N4, N5, N6 find a complex signal of 1 percent in the real inputs of window 8?

The label is made up: signal + noise (5 percent of the noise is shared by all stocks of a day). No real return is used.
recovery = 1 - mean((signal - forecast)^2) / mean(signal^2) on the test days; 1 = found in full, 0 = as good as no forecast.
"""

import time

import numpy as np
import torch

from src.tchin.neural.dataset import Panel, sequences, split
from src.tchin.neural.train import fit

from ..training import run as tr
from .run import OUT, save

WINDOW, RHO = 8, 0.01


def signals(z, seq, names):
    i = {n: j for j, n in enumerate(names)}
    a, b = z[:, i["gap5"]], z[:, i["ret20"]]
    s, x = z[:, i["sens_usd_krw"]], z[:, i["shock_usd_krw"]]
    r = seq[:, :, i["ret1"]]
    return {
        "pair": s * x,
        "triple": s * x * a,
        "state": a * b * np.sign(z[:, i["shock_vix"]]),
        "path": r[:, -4] * r[:, -11],  # the stock's returns 3 and 10 days ago
    }


def main():
    tr.save = lambda *a, **k: None
    u = tr.bounded_load()
    start, end = tr.ex.rd.bounds(u, WINDOW)
    near = np.flatnonzero(u.day < end)
    parts = {k: np.searchsorted(near, v) for k, v in split(u, start, end, 1, u.zu).items()}
    sam = u.samsung[near]
    parts["test"] = parts["test"][~sam[parts["test"]]]
    x, stock, day = u.x[1][np.ix_(near, u.cols)], u.stock[near], u.day[near]
    p = Panel(x, np.zeros(len(near)), stock, day, tr.ex.DEVICE)
    p.scale(parts["refit"])
    z = p.z.cpu().numpy()
    seq = np.concatenate([sequences(p.z, p.stock, p.days, ix, 11)[0].cpu().numpy() for ix in torch.arange(len(near), device=p.x.device).split(50000)])
    rng = np.random.default_rng(0)
    noise = np.sqrt(0.05) * rng.standard_normal(day.max() + 1)[day] + np.sqrt(0.95) * rng.standard_normal(len(near))
    rows = []
    for name, s in signals(z, seq, [u.names[c] for c in u.cols]).items():
        s = np.clip(s / s[parts["refit"]].std(), -5, 5)
        s = np.sqrt(RHO) * (s - s[parts["refit"]].mean()) / s[parts["refit"]].std()
        p = Panel(x, s + np.sqrt(1 - RHO) * noise, stock, day, tr.ex.DEVICE)
        for model in ("N3-B", "N4", "N5", "N6"):
            path = OUT / f"planted_{name}_{model}.pt"
            path.unlink(missing_ok=True)
            t = time.perf_counter()
            f, info = fit(model, p, parts, tr.BASE, path)
            true = s[parts["test"]]
            rows.append(dict(signal=name, model=model, recovery=1 - np.mean((true - f) ** 2) / np.mean(true**2), corr=np.corrcoef(true, f)[0, 1],
                             best_epoch=info["best_epoch"], seconds=time.perf_counter() - t))
            print(rows[-1], flush=True)
            save("planted", rows)


if __name__ == "__main__":
    main()
