"""Stage 1: planted signals on the real X (RA-SPEC §10.2). The oracle S is an evaluation reference, never a target.

    Y = sqrt(rho) S(X) + sqrt(1 - rho) eps,  E[S] = 0, Var(S) = 1, eps ~ N(0, 1)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.tchin.ra.features import Inputs

SIGNALS = ("linear5", "nvda_x_fx", "regime_sign", "nonlinear_lag", "xor3")
JUDGED = SIGNALS[:4]  # xor3 is the optional third-order signal; a pair model is not expected to find it


def signals(inp: Inputs) -> pd.DataFrame:
    """S(X) per day from days <= t. A missing input contributes 0. Unit variance over the usable days."""
    u = inp.stage(len(inp.frame), rs=(4,)).u[4].double().cpu().numpy()  # windows of 1, 5, 20, 120 days
    at = {g: i for i, g in enumerate(inp.layout.names)}
    sam, nv, fx = u[:, at["samsung"]], u[:, at["nvda"]], u[:, at["usd_krw"]]
    vix = inp.frame["index_vix_close"].ffill()
    calm = np.where(vix > vix.rolling(250, min_periods=60).median(), -1.0, 1.0)
    s = pd.DataFrame({
        "linear5": sam[:, 1],
        "nvda_x_fx": nv[:, 1] * fx[:, 1],
        "regime_sign": sam[:, 1] * calm,
        "nonlinear_lag": np.tanh(sam[:, 0]) * np.tanh(sam[:, 2]) + 0.5 * np.abs(sam[:, 1]),
        "xor3": np.sign(sam[:, 1]) * np.sign(nv[:, 1]) * np.sign(fx[:, 1]),
    })
    use = s.iloc[inp.lookback - 1:]
    s = (s - use.mean()) / use.std(ddof=0)
    s.iloc[: inp.lookback - 1] = np.nan
    return s


def make_tasks(inp: Inputs, cfg: dict):
    """(tasks, S). One noise draw (one seed by user instruction), shared by all tasks; horizon 1, no overlap."""
    from src.tchin.ra.run import Task

    s = signals(inp)
    eps = np.random.default_rng(cfg["seed"]).standard_normal(len(s))
    tasks, truth = [Task("null|0", 1, np.where(s["linear5"].notna(), eps, np.nan))], {"null|0": np.zeros(len(s))}
    for name in SIGNALS:
        for rho in cfg["synthetic"]["rho"]:
            if rho > 0:
                key = f"{name}|{rho:g}"
                truth[key] = np.sqrt(rho) * s[name].to_numpy()
                tasks.append(Task(key, 1, truth[key] + np.sqrt(1 - rho) * eps))
    return tasks, truth


def recovery(test: pd.DataFrame, truth: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per task: noise-free recovery (the fixed criterion) and realized R2 / realized oracle R2."""
    rows = []
    for key, g in test.groupby("task", sort=False):
        name, rho = key.split("|")
        rho = float(rho)
        sig, y, m, fold = truth[key][g["pos"]], g["y"].to_numpy(), g["m"].to_numpy(), g["fold"].to_numpy()
        row = {"signal": name, "rho": rho, "n": len(g), "lam_l": g["lam_l"].mean(), "lam_c": g["lam_c"].mean()}
        base = ((y - m) ** 2).sum()

        def share(mu: np.ndarray, at=slice(None), sig=sig, m=m) -> float:
            return float(1 - ((sig - mu)[at] ** 2).sum() / ((sig - m)[at] ** 2).sum())

        for tag, col in (("raw", "mu_raw"), ("cal", "mu")):
            mu = g[col].to_numpy()
            row[f"r2_{tag}"] = 1 - ((y - mu) ** 2).sum() / base
            if rho > 0:
                row[f"recovery_{tag}"] = share(mu)
        if rho > 0:
            row["r2_oracle"] = 1 - ((y - sig) ** 2).sum() / base
            row["realized_recovery_cal"] = row["r2_cal"] / row["r2_oracle"]
            by = [share(g["mu"].to_numpy(), fold == k) for k in np.unique(fold)]
            row |= {"fold_median": float(np.median(by)), "fold_min": min(by), "fold_max": max(by)}
        rows.append(row)
    return pd.DataFrame(rows)
