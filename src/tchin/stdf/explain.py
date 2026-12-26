"""What the fitted linear parts look like: lag, state, factor and exposure coefficients, their stability and a
perturbation check (paper §7.3). Associations of a forecasting rule, not causal effects."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.tchin.ra.shortcuts import standardize
from src.tchin.stdf import models as M
from src.tchin.stdf.data import basis, lag_inputs

DELTA = 0.01  # a 1% daily return


def stability(part: str, c: np.ndarray) -> dict:
    """c [blocks, inputs]: cosine of neighbouring blocks and how often a coefficient has its more frequent sign."""
    a = np.linalg.norm(c, axis=1)
    use = (a[1:] > 0) & (a[:-1] > 0)
    cos = (c[1:] * c[:-1]).sum(1)[use] / (a[1:] * a[:-1])[use]
    up = (c > 0).mean(0)
    return {"part": part, "blocks": len(c), "inputs": c.shape[1], "cosine_next_block": float(cos.mean()) if use.any() else np.nan,
            "lowest_cosine": float(cos.min()) if use.any() else np.nan, "same_sign_share": float(np.maximum(up, 1 - up).mean()),
            "never_changed_sign": float(((up == 0) | (up == 1)).mean())}


def lag_rows(d, fam: M.Family, st) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Coefficients of the setting served in each block, the effect of a 1% move of one series on one past day by formula
    and by recomputing the forecast, and the largest gap between coefficients times inputs and the saved forecast."""
    q, rows, moves, gap = fam.extra, [], [], 0.0
    B = basis(d.cfg["lag"]["bins"])
    bins = d.cfg["lag"]["bins"]
    for k, v in enumerate(d.starts):
        i = st.choice[0, k]
        if v < d.first_test or i < 0:
            continue
        part, j = divmod(i, len(d.cfg["lag"]["alphas"]))
        x, names, (b, first) = q["x"][part], q["names"][part], q["coef"][part, v]
        b = b[j]
        z, t = standardize(x, slice(first, v)), slice(v, min(v + 250, d.n))
        mean = q["level"][t]
        gap = max(gap, float(np.nanmax(np.abs(mean + z[t] @ b - fam.c[i, t]))))
        rows += [{"model": "L0", "block": v, "input": n, "coef": c, "lambda": st.lam[0, k]} for n, c in zip(names, b, strict=True)]
        keys, m = list(dict.fromkeys(n.rsplit(" ", 1)[0] for n in names[15:])), 15
        raw = np.column_stack([d.series[s] for s in keys])[: v + 1]
        for s, key in enumerate(keys):
            for lag in (0, 1, 3, 10, 40):
                if not np.isfinite(raw[v - lag, s]):
                    continue
                w = raw[-130:].copy()
                w[-1 - lag, s] += DELTA
                x2 = x[: v + 1].copy()
                x2[v, m:] = lag_inputs(w, B)[-1].reshape(-1)
                moved = standardize(x2, slice(first, v))[v] @ b - z[v] @ b
                n_bin = next(n for n, (lo, hi) in enumerate(bins) if lo <= lag <= hi)
                one = x[: v + 1].copy()  # by formula: one coefficient, one weight, the scale of its column
                seen = np.isfinite(raw[v - bins[n_bin][1]: v - bins[n_bin][0] + 1, s]).sum()
                col = m + len(bins) * s + n_bin
                one[v, col] += DELTA / seen
                by_formula = b[col] * (standardize(one, slice(first, v))[v, col] - z[v, col])
                moves.append({"block": v, "series": key, "lag": lag, "change_bp": moved * 1e4, "formula_bp": by_formula * 1e4})
    return pd.DataFrame(rows), pd.DataFrame(moves), gap


def save(b, keep: dict, out) -> dict:
    """artifacts/coefficients.parquet, stability.csv, sensitivity.csv."""
    # REQ: STDF paper §7.3 (lag and dynamic coefficients, uncertainty, shrinkage, fallback; stability; perturbation)
    d, stab, parts = b.d, [], []
    fam, st = b.st["CC", "L0"]
    lag, moves, gap = lag_rows(d, fam, st)
    parts.append(lag)
    both = lag.pivot(index="block", columns="input", values="coef")
    stab.append(stability("L0, the 15 direct inputs", both[d.names["close"]].to_numpy()))
    stab.append(stability("L0, lag windows of samsung, sox and kospi", both[[c for c in both if c.rsplit(" ", 1)[0] in d.cfg["lag"]["r0_series"]]].to_numpy()))
    fam, st = b.st["CC", "K-dlm"]
    path = []
    for k, v in enumerate(d.starts):
        if v < d.first_test or st.choice[0, k] < 0:
            continue
        t = np.arange(v, min(v + 250, d.n))
        mean, sd = (fam.extra[q][st.choice[0, k], t] for q in ("state", "state_sd"))
        for j, n in enumerate(d.names["close"]):
            path.append(pd.DataFrame({"model": "K-dlm", "block": v, "input": n, "coef": mean[:, j], "sd": sd[:, j], "lambda": st.lam[0, k],
                                      "origin": d.dates[t], "last_label_origin": d.dates[t - 1]}))
    path = pd.concat(path, ignore_index=True)
    parts.append(path)
    stab.append(stability("K-dlm, first day of each block", path.groupby(["block", "input"]).coef.first().unstack().to_numpy()))
    r = keep["F1"]
    for j, name in enumerate(("market", "semiconductor")):
        c = np.stack([q[j] for v, q in r["factor_coef"].items() if v >= d.first_test])
        cols = [f"input {i}" for i in range(c.shape[1])]
        parts.append(pd.DataFrame(c, columns=cols, index=[v for v in r["factor_coef"] if v >= d.first_test]).rename_axis("block").reset_index()
                     .melt("block", var_name="input", value_name="coef").assign(model=f"factor forecast, {name}"))
        stab.append(stability(f"factor forecast, {name}", c))
        beta = r["beta"][0, d.first_test:, j]
        parts.append(pd.DataFrame({"model": "exposure of Samsung", "input": name, "coef": beta, "origin": d.dates[d.first_test:]}))
        stab.append(stability(f"exposure of Samsung, {name}", beta[::250, None]) | {"mean": beta.mean(), "sd": beta.std()})
    pd.concat(parts, ignore_index=True).to_parquet(out / "artifacts" / "coefficients.parquet", index=False)
    pd.DataFrame(stab).to_csv(out / "stability.csv", index=False)
    g = moves.assign(size=moves["change_bp"].abs()).groupby(["series", "lag"])
    g.agg(blocks=("size", "size"), mean_change_bp=("change_bp", "mean"), mean_size_bp=("size", "mean"), largest_bp=("size", "max")).to_csv(out / "sensitivity.csv")
    return {"lag_coefficients_times_inputs_gap": gap, "perturbation_gap_bp": float((moves["change_bp"] - moves["formula_bp"]).abs().max())}
