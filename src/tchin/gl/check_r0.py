"""Re-check of the saved R0 (nothing of R0 is changed): reproduction, no use of the future, label ends, US clock, R2 and money by other code.

    python -m src.tchin.gl.check_r0
"""
# REQ: SPEC-§9-05, SPEC-§1.2-02, SPEC-§1.2-03, SPEC-§8.1-02, PAPER-§8.2-05
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.tchin.ra import run as rr
from src.tchin.stdf import models as M
from src.tchin.stdf.data import load
from src.tchin.train import manifest as mf

SAVED, OUT = Path("experiments/ra_tchin_g22/predictions.parquet"), Path("experiments/r0_check")
LABEL = {1: "CC", 5: "h5", 20: "h20", 60: "h60", 120: "h120"}
US = {"index_sox_close": "index_sox_close__ret"}


def money(forecast: np.ndarray, open_: np.ndarray, close: np.ndarray, start: float = 1e7, band: float = 0.003, cost: float = 0.0015) -> float:
    """Plain loop, written apart from the project's simulator: the decision of day t is filled at the next open that exists."""
    cash, shares, want, last = start, 0.0, False, np.nan
    for t in range(len(forecast)):
        if np.isfinite(open_[t]):
            if want and shares == 0:
                shares, cash = cash / (open_[t] * (1 + cost)), 0.0
            elif not want and shares > 0:
                cash, shares = shares * open_[t] * (1 - cost), 0.0
        last = close[t] if np.isfinite(close[t]) else last
        if np.isfinite(forecast[t]):
            want = True if forecast[t] > band else False if forecast[t] < -band else want
    return cash + (shares * last if shares else 0.0)


def label_ends(d, h: int) -> int:
    """Smallest distance (days) between the end of a training label and the start of the forecast block; must be 0 or more."""
    y, gap = d.y[LABEL[h]], []
    for v in d.starts:
        if v < d.first_test:
            continue
        fold = SimpleNamespace(fold_id=v, train=range(v - 250), search=range(250), confirm=range(min(250, d.n - v)))
        a, s0, c0, _ = rr.bounds(fold, d.rc)
        for end in (a, s0, c0):
            gap.append(end - 1 - (rr.segment([rr.Task("y", h, y)], end, d.rc).rows[0].max() + h))
        assert c0 == v
    return min(gap)


def main() -> int:
    d, saved = load("s0_v4"), pd.read_parquet(SAVED)
    saved = saved[saved["model_id"] == "R0"]
    x, first, out, own = d.x["close"], d.first_test, {}, {}
    for h, k in LABEL.items():
        own[h] = M.r0(d, x, d.y[k], h)
        s = saved[saved["horizon"] == h].set_index("origin").reindex(d.dates)["mu_calibrated"].to_numpy()
        ok = np.isfinite(s)
        out[h] = {"days": int(ok.sum()), "largest_difference_from_saved": float(np.abs(own[h] - s)[ok].max()), "label_end_gap_days": label_ends(d, h)}

    # everything after day T is replaced by noise: inputs of the days after T, and labels that end after T
    rng = np.random.default_rng(0)
    for T in (2300, 3400, 4600, 5800):
        for h, k in LABEL.items():
            x2, y2 = x.copy(), d.y[k].copy()
            x2[T + 1 :] = rng.standard_normal(x2[T + 1 :].shape)
            y2[T + 1 - h :] = rng.standard_normal(len(y2[T + 1 - h :]))
            gap = np.abs(M.r0(d, x2, y2, h)[first : T + 1] - own[h][first : T + 1]).max()
            out[h]["largest_change_when_the_future_changes"] = max(out[h].get("largest_change_when_the_future_changes", 0.0), float(gap))

    # clock: the US session behind each row must have ended and been published before 18:00 KST of that row
    o = pd.read_parquet("data/clean/s0_v4/observations.parquet", columns=["event_time", "available_at", "column", "value"])
    o = o[(o["column"] == "index_sox_close") & (pd.to_datetime(o["event_time"]) < d.dates[-1])].dropna(subset=["available_at"])
    o = o.assign(session=pd.to_datetime(o["event_time"]).dt.tz_localize(None).dt.normalize(), at=pd.to_datetime(o["available_at"]).dt.tz_convert("Asia/Seoul")).sort_values("session")
    r = pd.Series(np.log(o["value"].to_numpy()), index=o["session"]).diff()
    prior = np.searchsorted(r.index.to_numpy(), d.dates.to_numpy(), side="left") - 1    # last session dated BEFORE the row
    same = np.searchsorted(r.index.to_numpy(), d.dates.to_numpy(), side="right") - 1
    row = d.frame["index_sox_close__ret"].to_numpy(float)
    m = np.isfinite(row) & (prior > 0)
    at = o["at"].to_numpy()[np.maximum(prior, 0)]
    cut = (d.dates + pd.Timedelta(hours=18)).tz_localize("Asia/Seoul")
    clock = {"rows": int(m.sum()), "equal_to_session_before_the_row": float(np.isclose(row, r.to_numpy()[prior], atol=1e-6)[m].mean()),
             "equal_to_session_of_the_same_date": float((np.isclose(row, r.to_numpy()[same], atol=1e-6) & (same != prior))[m].mean()),
             "published_by_cutoff": float((pd.DatetimeIndex(at)[m] <= cut[m]).mean())}

    # R2 and money without the project's scoring code; prices straight from the observations
    q = pd.read_parquet("data/clean/s0_v4/observations.parquet", columns=["event_time", "column", "value"])
    q = q[q["column"].isin(["kr_005930_open", "kr_005930_close"])]
    q = q.assign(event_time=pd.to_datetime(q["event_time"])).pivot(index="event_time", columns="column", values="value").reindex(d.dates)
    traded = d.frame["origin_traded"].to_numpy(bool)
    op, cl = (q[f"kr_005930_{c}"].where(traded & (q["kr_005930_open"] > 0)).to_numpy(float) for c in ("open", "close"))
    logs = np.log(cl)
    for h in LABEL:
        s = saved[saved["horizon"] == h].set_index("origin").reindex(d.dates)
        y = np.full(d.n, np.nan)
        y[: d.n - h] = logs[h:] - logs[: d.n - h]
        f, base = s["mu_calibrated"].to_numpy(), s["m_hist"].to_numpy()
        past = np.array([np.nanmean(y[: t - h + 1]) if t >= h else np.nan for t in range(first, d.n)])
        ok = np.isfinite(y) & np.isfinite(f)
        out[h] |= {"r2_against_saved_mean": float(1 - np.square(y - f)[ok].sum() / np.square(y - base)[ok].sum()),
                   "r2_against_daily_updated_mean": float(1 - np.square(y - f)[ok].sum() / np.square(y[first:] - past)[ok[first:]].sum()),
                   "label_difference": float(np.nanmax(np.abs(y - s["y_true"].to_numpy())))}
    f1 = saved[saved["horizon"] == 1].set_index("origin").reindex(d.dates)["mu_calibrated"].to_numpy()[first:]
    cash = {"r0_krw": money(f1, op[first:], cl[first:]), "hold_krw": money(np.ones(d.n - first), op[first:], cl[first:])}
    leak = any(v["largest_change_when_the_future_changes"] > 1e-9 or v["label_end_gap_days"] < 0 for v in out.values()) or clock["published_by_cutoff"] < 1 or clock["equal_to_session_of_the_same_date"] > 0.01
    OUT.mkdir(parents=True, exist_ok=True)
    mf.write_json(OUT / "check.json", {"leak": leak, "horizons": {str(k): v for k, v in out.items()}, "clock": clock, "money": cash, "last_day": str(d.dates[-1].date()),
                                       "saved_sha256": mf.sha256_file(SAVED), "written_at": mf.utc_now(), **mf.git_info()})
    print(pd.DataFrame(out).T.to_string(), "\n", clock, "\n", cash, "\nleak:", leak)
    return int(leak)


if __name__ == "__main__":
    sys.exit(main())
