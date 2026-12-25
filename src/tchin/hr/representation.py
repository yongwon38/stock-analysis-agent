"""How much of each noise-free planted signal the designs can represent (HR-SPEC §9.1: basis projection R2, exact features).

    python -W ignore -m src.tchin.hr.representation
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.hr import solvers
from src.tchin.hr.features import Designs
from src.tchin.hr.synthetic import CONFIG, OUT, known_design, signals
from src.tchin.ra import run as rr

NAMES = ("linear", "spline:4", "spline:8", "pair:10", "pair:20", "lag:2", "lag:4", "regime:target", "regime:all")


def main() -> int:
    cfg = rr.load_config(CONFIG)
    rc = rr.load_config(Path(cfg["inputs"]))
    ctx = rr.context(rc)
    ds = Designs(rr.make_inputs(ctx, rc, "cpu"), cfg)
    v = cfg["grid"]["first_test"]
    s = signals(ds, v)
    fit, out = np.arange(ds.inp.lookback - 1, v), np.arange(v, len(s))
    rows = []
    for sig in s:
        y = s[sig].to_numpy()
        xs = {n: ds.get(n, v)[0] for n in NAMES} | {"basis of the true variables": known_design(ds, sig, y, "basis")("", v)[0]}
        for name, x in xs.items():
            m, sd = x[fit].mean(0), x[fit].std(0)
            z = np.where(sd > 1e-8, (x - m) / np.where(sd > 1e-8, sd, 1), 0)
            b = solvers.ridge(*solvers.gram(z[fit], (y[fit] - y[fit].mean())[:, None]), [1e-4])[0, :, 0]
            f = y[fit].mean() + z @ b
            rows.append({"signal": sig, "design": name, **{f"r2_{k}": 1 - ((y[q] - f[q]) ** 2).sum() / ((y[q] - y[fit].mean()) ** 2).sum()
                                                           for k, q in (("train", fit), ("later", out))}})
    z, u, zn = ds.stage(v)
    own = u[:, ds.at["samsung"]]
    exact = {f"ret_{w}d vs {w}-day window": float(np.corrcoef(z[fit, zn.index(c)], own[fit, k])[0, 1])
             for w, c, k in ((1, "ret_lag0", 0), (5, "ret_5d", 1), (20, "ret_20d", 2))}
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "representation.csv", index=False)
    pd.Series(exact, name="correlation").to_csv(OUT / "exact_features.csv")
    print(t.pivot(index="design", columns="signal", values="r2_later").round(3).to_string())
    print(exact)
    return 0


if __name__ == "__main__":
    sys.exit(main())
