"""Exploratory follow-ups, written after the first tables had been read (rules.yaml, added_after_first_results)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from experiments.gl_chin_diagnosis import analyse as an
from experiments.gl_chin_diagnosis import diagnose as dg
from src.tchin.gl import run_derived as rd
from src.tchin.models.baselines.deep import resolve_device


def main() -> None:
    u, dev = dg.setup(), resolve_device()
    dg.add_r0_columns(u)
    # shortcuts order: ret_lag0..4, ret_5d, ret_20d, vol_5d, vol_20d, sector(SOX) 1,5,20, market(KOSPI) 1,5,20
    r = u.r0_at
    sets = {"a_15": r, "a_without_lags_1_4": [q for i, q in enumerate(r) if i not in (1, 2, 3, 4)], "a_without_SOX": [q for i, q in enumerate(r) if i not in (9, 10, 11)], "a_without_KOSPI": [q for i, q in enumerate(r) if i not in (12, 13, 14)],
            "a_only_lags_0_4": r[:5], "a_only_SOX": r[9:12], "b_24_stock_columns": [q for q, m in zip(u.f4, u.market, strict=True) if not m], "c_40_and_15": [*u.f4, *r]}
    none, F, at = torch.zeros((2, 0), dtype=torch.long, device=dev), {}, []
    for k in dg.WINDOWS:
        for j, h in enumerate(u.hs):
            P = rd.Problem(u, k, h, u.z[:, j], dev)
            for who, Q in (("samsung", dg.retune(P, who="samsung")), ("pooled", P)):
                for n, c in sets.items():
                    F.setdefault(f"{n}|{who}/{h}", []).append(dg.forecast(Q, dg.fit(Q, c, none)))
        at.append(P.row[dg.test_rows(P)])
    R = an.Real(u)
    assert (np.concatenate(at) == R.at).all()
    F = {n: np.concatenate(v) for n, v in F.items()}
    split, zero, rows = u.base["window"]["first_test"] + 8 * u.base["window"]["step"], np.zeros(len(R.at)), []
    for h in u.hs:
        for n in [n for n in F if n.endswith(f"/{h}")]:
            q = an.against(R, "samsung_" + n.split("/")[0] if "samsung" in n else n.split("/")[0], F[n], zero, "past mean", h, split)
            if "a_15" not in n:
                b = an.against(R, "samsung_x", F[n], F[f"a_15|{'samsung' if 'samsung' in n else 'pooled'}/{h}"], "a_15", h, split)
                q |= {"samsung_vs_a15": b["samsung_gain"], "samsung_vs_a15_lo": b["samsung_lo"], "samsung_vs_a15_hi": b["samsung_hi"]}
            rows.append(q)
    pd.DataFrame(rows).to_csv(dg.OUT / "followup_columns.csv", index=False)
    # without window 0
    old = pd.read_parquet("experiments/gl_chin4/artifacts/predictions.parquet")
    out = []
    for h in u.hs:
        me = R.me & np.isfinite(R.y[h])
        p = old[old["h"] == h].set_index("date").reindex(u.d.dates[R.day[me]])
        g4 = p["GSL"].to_numpy(float) - p["base"].to_numpy(float)
        S = {m: (R.unit[h] * f)[me] for m, f in {**{m: R.F[f"{m}/{h}"].astype(float) for m in R.names if "#" not in m}, "r0_own": R.r0[h]}.items()} | {"earlier_gl_chin": g4}
        y, w = R.y[h][me], R.window[me]
        for m, f in S.items():
            ok = np.isfinite(f) & np.isfinite(S["r0_own"]) & np.isfinite(g4)
            r2 = lambda q: 1 - ((y - f)[q] ** 2).sum() / (y[q] ** 2).sum()  # noqa: E731, B023
            out.append({"h": h, "variant": m, "all": r2(ok), "without_window_0": r2(ok & (w > 0)), **{f"w{k}": r2(ok & (w == k)) for k in dg.WINDOWS}})
        for m in R.names:
            if "#" in m or m.startswith("samsung"):
                continue
            ok = R.member & np.isfinite(R.z[h]) & (R.window > 0)
            e = pd.DataFrame({"d": R.day[ok], "a": R.z[h][ok] ** 2, "b": (R.z[h] - R.F[f"{m}/{h}"])[ok] ** 2}).groupby("d").mean()
            lo, hi = an.ci(((e.a - e.b) / e.a.mean()).to_numpy(), h)
            out.append({"h": h, "variant": m + " (99 stocks)", "without_window_0": 1 - e.b.mean() / e.a.mean(), "lo": lo, "hi": hi})
    pd.DataFrame(out).to_csv(dg.OUT / "without_window_0.csv", index=False)
    # penalty by all earlier windows
    c = pd.concat([pd.read_parquet(dg.ART / f"curves_{k:02d}.parquet") for k in dg.WINDOWS])
    c, res = c[c["variant"] == "static"], []
    for h, g in c.groupby("h"):
        t = g.pivot(index="window", columns="candidate", values="test")
        s = g.pivot(index="window", columns="candidate", values="search")
        for name, crit in (("mean search error of this and earlier windows", s.expanding().mean()), ("search error of this window only, no one-standard-error rule", s)):
            pick = crit.idxmin(axis=1)
            e = np.array([t.loc[k, pick[k]] for k in t.index])
            res.append({"h": h, "choice": name, "gain": 1 - e.mean() / t[-1].mean(), "without_window_0": 1 - e[1:].mean() / t[-1].iloc[1:].mean(), "past_mean_chosen": int((pick == -1).sum())})
        e = g[g["chosen"]].groupby("window")["test"].first()
        res.append({"h": h, "choice": "as built", "gain": 1 - e.mean() / t[-1].mean(), "without_window_0": 1 - e.iloc[1:].mean() / t[-1].iloc[1:].mean(), "past_mean_chosen": int((g[g["chosen"]]["candidate"] == -1).sum())})
    pd.DataFrame(res).to_csv(dg.OUT / "followup_choice.csv", index=False)


if __name__ == "__main__":
    main()
