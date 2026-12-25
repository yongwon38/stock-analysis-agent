"""Checks and records of the single-stock stages: daily ledger, perturbation, residual shift, cost (HR-SPEC §4.2, §5.4, §11.2)."""
from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.tchin.hr import single as sg
from src.tchin.hr.core import Series, starts
from src.tchin.hr.features import Designs, shift_z
from src.tchin.ra import run as rr
from src.tchin.ra.features import stem

SHIFT = 0.1  # of a training standard deviation


def chain_of(label: str, h: int, res: dict) -> list[str]:
    """The stage and every stage below it."""
    out = [label]
    while (low := res[h, out[-1]][1]) is not None:
        out.append(low)
    return out


def fits(res: dict, labels: dict[str, str], series: dict[int, Series], ds: Designs, cfg: dict) -> dict:
    """{(label, h, block): (terms function, column names, training rows, setting, lambda)} of the served fits in the test windows."""
    out = {}
    for h, sr in series.items():
        for label, name in labels.items():
            st = res[h, label][0]
            target = sg.linear_target(sr, cfg) if name == "H0" else sr.y - st.base
            for k, v in enumerate(starts(cfg, sr.y.shape[1])):
                if v >= cfg["grid"]["first_test"] and st.choice[0, k] >= 0:
                    s = st.extra["settings"][st.choice[0, k]]
                    out[label, h, v] = (*sg.fitted(name, s, sr, 0, target, ds, v, cfg), s, st.lam[0, k])
    return out


def daily_ledger(fit: dict, res: dict, ds: Designs, n: int, step: int, path: Path) -> float:
    """lambda x term of every forecast, spline columns summed per variable. Returns the largest gap after reading the file back."""
    # REQ: HR-SPEC-§5.4 (the terms of each forecast are stored and add up to it)
    parts = []
    for (label, h, v), (terms, names, _, s, lam) in fit.items():
        t = np.arange(v, min(v + step, n))
        x = pd.DataFrame(lam * terms(ds.get(s.design, v)[0][t]), columns=[c.split("#")[0] for c in names]).T.groupby(level=0).sum().T
        parts.append(pd.DataFrame({"stage": label, "h": h, "pos": np.repeat(t, x.shape[1]), "term": np.tile(x.columns, len(t)),
                                   "value": x.to_numpy().ravel()}))
    out = pd.concat(parts, ignore_index=True).astype({"stage": "category", "term": "category", "h": "int16", "pos": "int32"})
    out.to_parquet(path, index=False)
    add = pd.read_parquet(path).groupby(["stage", "h", "pos"], observed=True)["value"].sum()
    gap = 0.0
    for label, h in {k[:2] for k in fit}:
        q = add.loc[label, h]
        at = q.index.to_numpy()
        ch = chain_of(label, h, res)
        # a lower stage without a fit in a block serves its own base there, so it adds nothing
        total = sum(add.loc[c, h].reindex(at).fillna(0.0).to_numpy() for c in ch if c != "R0-locked")
        bottom = res[h, "R0-locked"][0].served[0, at] if ch[-1] == "R0-locked" else res[h, "level"][0][0, at]
        gap = max(gap, float(np.abs(bottom + total - res[h, label][0].served[0, at]).max()))
    return gap


class ShiftedInputs:
    """RA inputs whose returns of ``group`` are moved from day ``v`` on, in the fit that forecasts block ``v`` only."""

    def __init__(self, inp, group: str, v: int, by: float):
        self.inp, self.group, self.v, self.by = inp, group, v, by

    def __getattr__(self, k):
        return getattr(self.inp, k)

    def stage(self, end: int, *a, **kw):
        s = self.inp.stage(end, *a, **kw)
        if end != self.v:
            return s
        z = shift_z(s.z.cpu().numpy(), s.z_names, self.group, self.v, self.by)
        return dataclasses.replace(s, z=s.z.new_tensor(z))


def perturbation(fit: dict, res: dict, ds: Designs, cfg: dict, n: int, r0: dict, r0_shifted: dict) -> pd.DataFrame:
    """Change of the whole forecast (bp) when one variable group rises by 0.1 sd, all stages of the chain recomputed."""
    # REQ: HR-SPEC-§5.4 (perturbation of the full forward pass, fold stability), HR-PAPER §4.3
    step, rows = cfg["grid"]["step"], []
    keys = sorted({k[:2] for k in fit})
    for v in sorted({k[2] for k in fit}):
        t = np.arange(v, min(v + step, n))
        for g in ds.at:
            other, change = ds.shifted(g, v, SHIFT), {}
            for (label, h, b), (terms, _, _, s, lam) in fit.items():
                if b == v:
                    change[label, h] = lam * (terms(other.get(s.design, v)[0][t]) - terms(ds.get(s.design, v)[0][t])).sum(1) if lam else np.zeros(len(t))
            for h in r0:
                change["R0-locked", h] = (r0_shifted[g][h] - r0[h])[0, t] if g in r0_shifted else np.zeros(len(t))
            for label, h in [*keys, *(("R0-locked", h) for h in r0)]:
                d = np.nansum([change[c, h] for c in chain_of(label, h, res) if (c, h) in change], axis=0)
                rows.append({"stage": label, "h": h, "block": v, "group": g, "mean_bp": 1e4 * d.mean(), "mean_abs_bp": 1e4 * np.abs(d).mean()})
    t = pd.DataFrame(rows)
    return t.groupby(["stage", "h", "group"]).agg(mean_bp=("mean_bp", "mean"), mean_abs_bp=("mean_abs_bp", "mean"),
                                                  sign_agreement=("mean_bp", lambda x: abs(np.sign(x).mean()))).reset_index()


def residual_shift(fit: dict, res: dict, labels: dict[str, str], series: dict[int, Series], ds: Designs, cfg: dict) -> pd.DataFrame:
    """What the next stage learns from: out-of-fold residuals, against the residuals of the lower stage refit on the same rows."""
    # REQ: HR-SPEC-§4.2 (warm-up share; difference between the out-of-fold and the refit lower stage), HR-PAPER §3.1
    out, step = [], cfg["grid"]["step"]
    for (label, h, v), (_, _, rows, s, _) in fit.items():
        low = res[h, label][1]
        if low is None:
            continue
        sr, st = series[h], res[h, label][0]
        e, test = (sr.y - st.base)[0], np.arange(v, min(v + step, sr.y.shape[1]))
        last = rows[rows >= v - 3 * step]
        row = {"stage": label, "h": h, "block": v, "rows": len(rows), "oof_sd": e[rows].std(), "oof_mean": e[rows].mean(),
               "oof_sd_last3": e[last].std(), "oof_mean_last3": e[last].mean(), "test_sd": np.nanstd(e[test]), "test_mean": np.nanmean(e[test])}
        if low in labels and (low, h, v) in fit:
            lt, _, _, ls, lam = fit[low, h, v]
            below = res[h, low][0]
            row["warmup_share"] = float((rows < below.extra["first_calibrated"][0]).mean())
            refit = sr.y[0, rows] - below.base[0, rows] - lam * lt(ds.get(ls.design, v)[0][rows]).sum(1)
            row |= {"refit_sd": refit.std(), "refit_mean": refit.mean()}
        x, xt = ds.get(s.design, v)[0][rows], ds.get(s.design, v)[0][test]
        sd = np.where(x.std(0) > 1e-8, x.std(0), np.inf)
        row |= {"feature_shift_max": float((np.abs(xt.mean(0) - x.mean(0)) / sd).max()),
                "feature_scale_ratio_max": float((xt.std(0) / sd).max())}
        out.append(row)
    return pd.DataFrame(out)


def availability(ctx, inp, cut: pd.DatetimeIndex, snapshot: str) -> pd.Series:
    """Per origin day: when the latest input observation that a forecast could use became available."""
    # REQ: HR-SPEC-§3 (feature_available_ts), SPEC-§1.2-01
    o = pd.read_parquet(Path("data/clean") / snapshot / "observations.parquet", columns=["column", "available_at"])
    used = {stem(c) for c in inp.columns} | {"kr_005930_close"}
    o = o[o["column"].isin(used)].dropna(subset=["available_at"]).sort_values("available_at")  # no time yet: not available
    left = pd.DataFrame({"cut": cut}).sort_values("cut")
    left["cut"] = left["cut"].astype(o["available_at"].dtype)
    o = o[["available_at"]].assign(seen=o["available_at"])
    got = pd.merge_asof(left, o, left_on="cut", right_on="available_at")
    return pd.Series(got["seen"].array, index=ctx.dates)


def latency(ctx, rc: dict, cfg: dict, fit: dict, labels: list[str], n: int, repeats: int = 30) -> pd.DataFrame:
    """Milliseconds from the input table to one new 1-day forecast: features, designs and every stage of the chain."""
    # REQ: HR-SPEC-§11.2 (batch-1 latency p50 / p95)
    v = max(k[2] for k in fit)
    tail = SimpleNamespace(frame=ctx.frame.iloc[-400:].reset_index(drop=True), feature_columns=ctx.feature_columns)
    rows = []
    for label in labels:
        need, t = [fit[c, 1, v] for c in label.split(">")], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            d = Designs(rr.make_inputs(tail, rc, "cpu"), cfg)
            for terms, _, _, s, lam in need:
                lam * terms(d.get(s.design, 400)[0][-1:]).sum()
            t.append(1e3 * (time.perf_counter() - t0))
        rows.append({"model": label.split(">")[-1], "ms_p50": np.quantile(t, 0.5), "ms_p95": np.quantile(t, 0.95)})
    return pd.DataFrame(rows)
