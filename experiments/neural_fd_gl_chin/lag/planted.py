"""Choose the penalties on made-up labels, then confirm on new draws. Rules: configs/neural_lag_chin.yaml."""

import time
from itertools import product

import numpy as np
import pandas as pd
import torch

from src.tchin.neural.dataset import sequences, split

from ..memory import run as m
from ..training import run as tr
from .model import OUT, D, R, RowsPanel, fit


def setup():
    tr.save = lambda *a, **k: None
    u = tr.bounded_load()
    start, end = tr.ex.rd.bounds(u, 8)
    near = np.flatnonzero(u.day < end)
    parts = {k: np.searchsorted(near, v) for k, v in split(u, start, end, 1, u.zu).items()}
    parts["test"] = parts["test"][~u.samsung[near][parts["test"]]]
    day = u.day[near]
    p = RowsPanel(u.x[1][np.ix_(near, u.cols)], np.zeros(len(near)), u.stock[near], day, tr.ex.DEVICE)
    p.scale(parts["refit"])
    names = [u.names[c] for c in u.cols]
    i = {n: j for j, n in enumerate(names)}
    seq = np.concatenate([sequences(p.z, p.stock, p.days, ix, 20)[0][:, :, [i["ret1"], i["shock_usd_krw"]]].cpu().numpy()
                          for ix in torch.arange(len(near), device=p.x.device).split(50000)])
    z = p.z.cpu().numpy()
    wide = np.zeros((len(near), 11, len(names)), np.float32)
    wide[:, :, [i["ret1"], i["shock_usd_krw"]]] = seq[:, -11:]
    made = m.planted(z, wide, names)
    made["pair"] = z[:, i["sens_usd_krw"]] * z[:, i["shock_usd_krw"]]
    far = seq[:, :-5].mean(1)
    made["smooth"] = far[:, 0] * far[:, 1]
    return p, parts, made, day


def trial(data, draw, signal, l_main, l_product):
    p, parts, made, day = data
    rng = np.random.default_rng(draw)
    y = np.sqrt(0.05) * rng.standard_normal(day.max() + 1)[day] + np.sqrt(0.95) * rng.standard_normal(len(day))
    s = made[signal]
    if s is not None:
        s = np.clip(s / s[parts["refit"]].std(), -5, 5)
        s = 0.1 * (s - s[parts["refit"]].mean()) / s[parts["refit"]].std()
        y = s + np.sqrt(0.99) * y
    p.y = torch.as_tensor(y, dtype=torch.float32, device=p.x.device)
    path = OUT / "planted.pt"
    path.unlink(missing_ok=True)
    t = time.perf_counter()
    f, info = fit(p, parts, path, l_main, l_product)
    row = dict(draw=draw, signal=signal, l_main=l_main, l_product=l_product, size=np.mean(f**2), best_epoch=info["best_epoch"])
    if s is not None:
        true = s[parts["test"]]
        row.update(recovery=1 - np.mean((true - f) ** 2) / np.mean(true**2), corr=np.corrcoef(true, f)[0, 1] if f.std() > 0 else 0.0)
    return row | dict(seconds=time.perf_counter() - t)


def main():
    OUT.mkdir(exist_ok=True)
    data = setup()
    t, rows = R["tune"], []
    for a, b in product(t["l_main"], t["l_product"]):
        rows += [trial(data, d, s, a, b) for d in t["draws"] for s in t["signals"]]
        pd.DataFrame(rows).to_csv(D / "tune.csv", index=False, float_format="%.10g")
    q = pd.DataFrame(rows)
    key = ["l_main", "l_product"]
    table = pd.concat([q[q.signal == "none"].groupby(key)["size"].max().rename("quiet"),
                       *[q[q.signal == s].groupby(key).recovery.mean().rename(s) for s in ("smooth", "pair")],
                       q.groupby(key).seconds.mean()], axis=1).reset_index()
    print(table.round(4).to_string(), flush=True)
    ok = table[table.quiet <= 0.005].sort_values(["smooth", *key])
    if ok.empty:
        print("FAIL: no quiet setting")
        return
    a, b = float(ok.iloc[-1].l_main), float(ok.iloc[-1].l_product)
    print("chosen", a, b, flush=True)
    c = R["confirm"]
    rows = [trial(data, d, s, a, b) for s in ("none", "smooth", *c["beside"]) for d in c["draws"]]
    q = pd.DataFrame(rows)
    q.to_csv(D / "confirm.csv", index=False, float_format="%.10g")
    print(q.groupby("signal", sort=False)[["size", "recovery", "corr", "best_epoch"]].agg(["mean", "min", "max"]).round(3).to_string())
    passed = bool((q[q.signal == "none"]["size"] <= 0.005).all() and q[q.signal == "smooth"].recovery.mean() >= 0.25)
    pd.DataFrame([dict(l_main=a, l_product=b, passed=passed)]).to_csv(D / "chosen.csv", index=False)
    print("PASS" if passed else "FAIL")


if __name__ == "__main__":
    main()
