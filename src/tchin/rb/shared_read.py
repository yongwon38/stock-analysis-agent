"""Reads the finished run of ``shared``: the gates for every model, with and without window 0, and how much noisier products are than assumed.

    python -m src.tchin.rb.shared_read
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import yaml

from src.tchin.hr.core import robust_scale, train_rows
from src.tchin.rb import shared as H
from src.tchin.rb import stages as S
from src.tchin.rb.diagnose import clipped
from src.tchin.rb.pairs import Dictionary
from src.tchin.rb.transfer import own_inputs
from src.tchin.stdf import panel as P


def noise_check(z: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(t of every product in one stock, true over assumed variance of its sum z e). e has mean zero whatever z is."""
    return (z * e[:, None]).sum(0) / np.sqrt((z ** 2).sum(0) * np.mean(e ** 2)), (z ** 2 * e[:, None] ** 2).sum(0) / ((z ** 2).sum(0) * np.mean(e ** 2))


def main() -> int:
    c = yaml.safe_load(H.CONFIG.read_text(encoding="utf-8"))
    d = S.load()
    kit, p, step = S.Kit(d), P.load(d, c["panel"]["size"]), d.cfg["grid"]["step"]
    member = p.rank <= c["panel"]["size"]
    noise = H.own_movement(d, p, member)
    f = np.load(H.OUT / "artifacts" / "forecasts.npz")
    todo = [(seed, *q) for seed in c["seeds"] for q in H.cells(c)]
    blocks = [d.first_test + step * w for w in c["windows"]]
    days = np.concatenate([np.arange(v, v + step) for v in blocks])
    y = [f["truth"][j][0] + np.sqrt(1 - q[3]) * H.day_signs(noise, np.random.default_rng(q[0]))[0] for j, q in enumerate(todo)]
    out = {}
    for name, part in {"all windows": slice(None), "without window 0": slice(step, None), **{f"window {w}": slice(i * step, (i + 1) * step) for i, w in enumerate(c["windows"])}}.items():
        at, rows = days[part], []
        for j, (seed, s, share, rho) in enumerate(todo):
            for m in ("shared", "samsung_alone", "pooled_ridge"):
                g, h = f[m][j, 0, part].astype(float), f["truth"][j][0, at].astype(float)
                see = f["member"][0, at] & np.isfinite(g)
                rows.append({"seed": seed, "signal": s, "sharing": share, "strength": rho, "model": m, "who": "samsung",
                             "recovery": 1 - ((h - g)[see] ** 2).sum() / (h[see] ** 2).sum() if rho else np.nan, "correction_share": np.mean(g[see] ** 2) / np.nanvar(y[j][at][see])})
        t = pd.DataFrame(rows)
        out[name] = {"shared": H.judge(t, c)}
        alone = t[t["model"] == "samsung_alone"]
        for m in ("pooled_ridge", "samsung_alone"):   # the same four numbers, only to compare; these models were not up for adoption
            out[name][m] = H.judge(pd.concat([t[t["model"] == m].assign(model="shared"), alone]), c)["values"]
    # under pure noise: is a product's sum as precise as the model assumes, and do stocks err together?
    u, check = H.day_signs(noise, np.random.default_rng(1)), []
    for v in blocks:
        ts, vs = [], []
        ok = np.isfinite(u) & member
        rows = [train_rows(ok[i], v, 1) for i in range(len(ok))]
        for i in [i for i in range(len(ok)) if len(rows[i]) >= c["panel"]["min_rows"]]:
            z = S.scale_fill(clipped(Dictionary(own_inputs(kit, p.ret_sd_obs[i]), d.cfg["pairs"], drop=tuple(c["products"]["drop"])).design(v), rows[i]), rows[i])
            a, b = noise_check(z[rows[i]], u[i, rows[i]] / robust_scale(u[i, rows[i]]))
            ts.append(a)
            vs.append(b)
        check.append({"block": v, "stocks": len(ts), "true_over_assumed_variance": float(np.nanmean(vs)), "largest_product": float(np.nanmax(np.nanmean(vs, 0)))})
    out["noise"] = check
    (H.OUT / "reading.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
