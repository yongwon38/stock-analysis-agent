"""Added after the results were seen (exploratory): how much of the gain is a level (one number per window) and how much moves with the day and the stock?
python -m experiments.fd_gl_chin.level      no training"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from experiments.fd_gl_chin.analyse import OUT, Scores
from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.gl import run_fd_gl as rg


def main() -> None:
    S, rows = Scores(rg.Setup(torch.device("cpu")), 2), []
    for who in ("99 stocks", "Samsung"):
        for h in S.hs:
            i, y, _ = S.rows(who, h)
            zero = S.loss(np.zeros(len(S.at)), who, h)
            d0, k = S.u.base["window"]["first_test"], S.window
            for m in ("M0", "static", "M1", "M2", "M3", "M4", "M5", "M6"):
                f = S.F[f"{m}/A/{h}"]
                g = pd.Series(f[S.member]).groupby(k[S.member]).mean() if who == "99 stocks" else pd.Series(f[S.me]).groupby(k[S.me]).mean()
                level = g.reindex(range(17)).to_numpy()[k]                       # mean forecast of the window, no label used
                a = (zero - S.loss(level, who, h)) / zero.mean()
                b = (S.loss(level, who, h) - S.loss(f, who, h)) / zero.mean()
                w = (zero.index.to_numpy() - d0) // 250
                r = {"on": who, "h": h, "model": m, "mean_label": float(y.mean()), "mean_forecast": float(f[i].mean())}
                for n, e in (("level", a), ("rest", b)):
                    lo, hi = block_bootstrap_ci(e.to_numpy(), max(20, 2 * h), n_boot=5000)
                    r |= {n: e.mean(), f"{n}_lo": lo, f"{n}_hi": hi, f"{n}_first8": e[w < 8].mean(), f"{n}_last9": e[w >= 8].mean()}
                rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "level_exploratory.csv", index=False)
    t.iloc[:, 5:] *= 100
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
