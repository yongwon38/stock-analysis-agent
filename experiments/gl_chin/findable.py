"""After the result: could the planted 1% signal be found at all? One weighted regression coefficient on the planted
feature itself, same training rows, windows and draw as the scored run. Not a gate and not a competing model: it is told the feature.

    PYTHONPATH=. python experiments/gl_chin/findable.py
"""
import numpy as np
import pandas as pd

from src.tchin.gl import run as g
from src.tchin.gl.data import load, relative_target

cfg = g.rr.load_config(g.CONFIG)
d, _ = load(cfg)
s, n, use, live = d.store, len(d.dates), g.members(d, cfg), relative_target(d, 3.0, cfg["exclude"])
rows = []
for signal in ("main", "pair"):
    y, f = (d.rows(a) for a in g.planted(d, live, signal, 1, cfg["synthetic"]))
    ok = use & np.isfinite(y)
    miss = tot = 0.0
    for k in cfg["synthetic"]["windows"]:
        a = cfg["window"]["first_test"] + 250 * k
        m = ok & g.label_masks(n, a, 250, [21])["refit"][s.day, 0]
        t = ok & (s.day >= a) & (s.day < a + 250)
        w = g.day_weight(s.day[m], n)
        b = (w * y[m] * f[m]).sum() / (w * f[m] ** 2).sum()
        e, q = ((f[t] * (1 - b)) ** 2).sum(), (f[t] ** 2).sum()
        miss, tot = miss + e, tot + q
        rows.append({"signal": signal, "window": k, "coefficient": b, "recovery": 1 - e / q})
    rows.append({"signal": signal, "window": "all", "coefficient": np.nan, "recovery": 1 - miss / tot})
r = pd.DataFrame(rows)
r.to_csv("experiments/gl_chin/findable.csv", index=False)
print(r.round(3).to_string(index=False))
