"""After the result, from saved forecasts (no training): is the rank correlation too good to be honest, and what is it made of?

    PYTHONPATH=. python experiments/gl_chin2/check.py

- later entry: the forecast of day t scored on the return that starts 1, 5 and 20 days later. A peek at the target would collapse at once.
- low volatility: minus the past volatility of the stock itself, no model.
- without low volatility: rank correlation left after the ranks of past volatility are taken out of forecast and return.
- other references: buying and holding Samsung and KOSPI over the same days, 0.15% per side.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.tchin.evaluation import portfolio as pf
from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.gl import run as g1
from src.tchin.gl import run2 as g2
from src.tchin.gl.data import load, relative_target

c, base = g2.read_config()
d, _ = load(base)
s, first, use = d.store, 1909, g1.members(d, base)
rel = relative_target(d, 3.0, base["exclude"])
ret = np.where(np.isfinite(rel), d.ret, np.nan)
names = {"ridge": "ridge", "lgbm": "lgbm", "main_only": "chin_main", "fixed": "fixed", "chin": "chin"}
F = {m: np.full(len(s.day), np.nan) for m in names.values()}
for k in range(17):
    z = np.load(g2.OUT / f"artifacts/real_{k:02d}.npz")
    for m, q in names.items():
        F[q][z["rows"]] = z[m]
G = {m: d.grid(np.arange(len(v)), np.where(use, v, np.nan)) for m, v in F.items()}
G["low volatility"] = d.grid(np.arange(len(s.day)), np.where(use, -d.sd, np.nan))
rows = []
for m, a in G.items():
    r = {"model": m, "rank_ic": np.nanmean(g1.daily_ic(a[first:], ret[first:]))}
    for lag in (1, 5, 20):
        r[f"entry_{lag}_later"] = np.nanmean(g1.daily_ic(a[first:-lag], ret[first + lag :]))
    left = []
    for t in range(first, len(ret)):
        ok = np.isfinite(a[t]) & np.isfinite(ret[t]) & np.isfinite(G["low volatility"][t])
        if ok.sum() < 5:
            continue
        x, y, v = (rankdata(q[t, ok]) for q in (a, ret, G["low volatility"]))
        if np.ptp(x) == 0:
            left.append(0.0)
            continue
        x, y, v = (q - q.mean() for q in (x, y, v))
        x, y = x - v * (x @ v) / (v @ v), y - v * (y @ v) / (v @ v)
        left.append(x @ y / np.sqrt((x @ x) * (y @ y)) if x @ x > 1e-6 else 0.0)
    r["without_low_volatility"] = np.mean(left)
    r["lo"], r["hi"] = block_bootstrap_ci(np.array(left), 20)
    rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(g2.OUT / "check.csv", index=False)
print(t.round(4).to_string(index=False))
low = g1.money(d, {"low volatility": G["low volatility"]}, first, base)
low = low[low["model"] == "low volatility"][["model", "cost", "final_krw", "max_drawdown", "turnover_per_year", "excess", "excess_lo", "excess_hi"]]
w = d.market.window(first, len(d.dates))
j = d.market.symbols.index("005930")
samsung = pf.START_CAPITAL * (1 + w.day[1, j]) * np.prod((1 + w.gap[2:, j]) * (1 + w.day[2:, j])) * (1 - 0.0015) ** 2
index = np.nancumsum(np.nan_to_num(d.day_x["index_kospi_close__ret"].to_numpy(float)[first + 1 :]))
low = pd.concat([low, pd.DataFrame([{"model": "Samsung held", "cost": 0.0015, "final_krw": samsung}, {"model": "KOSPI held", "cost": 0.0, "final_krw": pf.START_CAPITAL * np.exp(index[-1])}])])
low.to_csv(g2.OUT / "check_money.csv", index=False)
print(low.round(4).to_string(index=False))
