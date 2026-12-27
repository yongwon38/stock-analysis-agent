"""Why the planted pair was missed: the parts of the forecasts in the failed test. Same draws, same rules, nothing is selected.

    python experiments/gl_chin4/diagnose.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.tchin.gl import own as ow
from src.tchin.gl import run3 as r3

r3.CONFIG = Path("configs/gl_chin4.yaml")
c, base = r3.read_config()
d, _ = r3.load(base)
u, dev, out = r3.Setup(d, c, base), torch.device("cuda"), Path("experiments/gl_chin4")
names, K = d.layout.names, 6
rows, blocks = [], []
for k in c["synthetic"]["windows"]:
    made = [r3.planted(u, "pair", q) for q in c["synthetic"]["draws"]]
    m = r3.chin(u, np.column_stack([a for a, _ in made]), u.members, u.members, 5, k, {}, dev)
    g, C = m["g"], u.w.own.shape[1]
    label = [f"main {q}" for q in u.w.own_columns] + [f"{names[i]} x {names[j]}" for i, j in g.mixed] + [f"main {q}" for q in names[3:]]
    label += [f"{names[3 + i]} x {names[3 + j]}" for i, j in g.market]
    kind = np.array(["own main"] * C + ["own x own" if j < 3 else "own x market" for _, j in g.mixed] + ["market main"] * (len(names) - 3) + ["market x market"] * len(g.market))
    true = next(i for i, q in enumerate(label) if q.startswith("own x ") and "usd_krw" in q)
    day = d.store.day[g.row]
    for q, draw in enumerate(c["synthetic"]["draws"]):
        parts = ow.block_outputs(g, m["B"][:, q], np.arange(m["end"]))
        on = np.unique(g.group[torch.nonzero(m["B"][:, q])[:, 0]].cpu().numpy())
        test, s = day >= m["start"], made[q][1][g.row]
        ok = test & np.isfinite(s) & np.isfinite(made[q][0][g.row])
        s2 = (s[ok] ** 2).sum()
        hit = parts[ok][:, on == true].sum(1)
        f = parts[ok].sum(1) + float(m["a"][q])
        rows.append({"window": k, "draw": draw, "recovery": 1 - ((s[ok] - f) ** 2).sum() / s2, "true_pair_found": bool((on == true).any()),
                     "recovery_true_pair_only": 1 - ((s[ok] - hit) ** 2).sum() / s2,
                     **{f"error_{t}": (parts[ok][:, (kind[on] == t) & (on != true)].sum(1) ** 2).sum() / s2 for t in np.unique(kind)}, "wrong_blocks": int((on != true).sum())})
        size = (parts[ok] ** 2).sum(0) / s2
        blocks += [{"window": k, "draw": draw, "block": label[on[i]], "kind": kind[on[i]], "size": size[i], "size_in_training": (parts[~test & u.members[g.row]][:, i] ** 2).mean() / 0.01} for i in np.argsort(-size)[:6]]
    del m
    torch.cuda.empty_cache()
t, b = pd.DataFrame(rows), pd.DataFrame(blocks)
t.to_csv(out / "diagnose.csv", index=False)
b.to_csv(out / "diagnose_blocks.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(t.round(3).to_string(), "\n", b.round(3).to_string())
print(json.dumps({str(k): int((np.unique(d.store.day[u.members & (d.store.day < 1909 + 250 * k)])).size) for k in (0, 8, 16)}))
