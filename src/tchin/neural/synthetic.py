"""Isolated planted targets. Never read the real panel."""

import numpy as np
import pandas as pd

from .dataset import Panel
from .train import fit


def signals(seed):
    rng = np.random.default_rng(seed)
    stock = np.repeat(np.arange(16), 600)
    day = np.tile(np.arange(600), 16)
    x = rng.normal(size=(len(day), 36)).astype("float32")
    x[:, 24:] = rng.normal(size=(600, 12))[day]
    a, b = x[:, 0], x[:, 1]
    lag = np.roll(a, 1)
    lag[day == 0] = 0
    pair = a * x[:, 24]
    return (
        x,
        day,
        stock,
        {
            "noise": 0 * a,
            "linear": a,
            "pair": pair,
            "regime": pair * np.sign(x[:, 29]),
            "order": lag - a,
            "triple": pair * b,
            "threshold": np.maximum(a - 1, 0),
            "subgroup": pair * (stock % 3 == 0),
        },
    )


def run(c, root, models, device):
    x, day, stock, targets = signals(c["seed"])
    parts = {
        key: np.flatnonzero(mask)
        for key, mask in (
            ("fit", day < 360),
            ("search", (day >= 360) & (day < 480)),
            ("refit", day < 480),
            ("test", day >= 480),
        )
    }
    noise = np.random.default_rng(c["seed"] + 1).normal(size=len(day))
    results = []
    for signal, target in targets.items():
        p = Panel(x, target + noise, stock, day, device)
        for model in models:
            path = root / f"{signal}_{model}.pt"
            pred, info = fit(model, p, parts, c, path)
            actual = target[parts["test"]]
            results.append(
                dict(
                    signal=signal,
                    model=model,
                    rmse=np.mean((actual - pred) ** 2) ** 0.5,
                    zero_rmse=np.mean(actual**2) ** 0.5,
                    **info,
                )
            )
            pd.DataFrame(results).to_csv(root / "synthetic.csv", index=False)
