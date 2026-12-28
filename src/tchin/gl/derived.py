"""The 40 derived variables of configs/gl_chin_derived.yaml. Every value of day t uses days up to t only."""
# REQ: SPEC-§1.2-02, SPEC-§1.2-03, SPEC-§1.2-04
from __future__ import annotations

import numpy as np
import pandas as pd

from src.tchin.gl.compact import CLIP, against_past, response_gap
from src.tchin.gl.sense import P, Rolling, own_inputs

YIELDS = {"ust_10y": "rate_us_10y_ust", "ust_2y10y": "rate_us_2y_10y_spread_ust"}


def yield_changes(change: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Stored daily change; where it is empty but the level moved, the move of the level. No new value stays missing."""
    d = np.concatenate([[np.nan], np.diff(level)])
    return np.where(np.isfinite(change), change, np.where(np.isfinite(d) & (d != 0), d, np.nan))


def moves(m: np.ndarray, h: int, least: float = 0.5) -> np.ndarray:
    """[n, k] sum of the daily changes of the last h days; a day without a new value adds nothing."""
    f = pd.DataFrame(m)
    return f.fillna(0.0).rolling(h).sum().where(f.notna().rolling(h).sum() >= max(1, least * h)).to_numpy()


def shocks(m: np.ndarray, h: int, days: int) -> np.ndarray:
    """[n, k] how unusual the last h days were against the ``days`` daily changes before them."""
    r = pd.DataFrame(m).rolling(days, min_periods=2 * days // 3)
    mean, sd = r.mean().shift(h), r.std().shift(h)
    return np.clip(((moves(m, h) - h * mean) / (sd.where(sd > 1e-10) * np.sqrt(h))).to_numpy(), -CLIP, CLIP)


def variables(own: pd.DataFrame, sd: np.ndarray, start: np.ndarray, day: np.ndarray, change: pd.DataFrame, level: pd.DataFrame, horizons, days: dict) -> tuple[dict, dict]:
    """({part: names}, {h: {name: [N]}}). ``own`` [N rows] columns of the stock, ``change`` [n days, 12] series, ``level`` [n days] of
    vix, ust_10y, ust_2y10y, usd_krw. Rows of a stock are consecutive days."""
    roll, m, q = Rolling(start), change.to_numpy(float), list(change)
    r, o = own[f"{P}_close__ret"].to_numpy(float), own_inputs(own, sd, start, Rolling(start))
    fixed = {"own": {k: o[k] for k in ("ret1", "ret5", "ret20", "ret60", "vol20", "volume60")},
             "level": {"vix_level": level["vix"].to_numpy(float)[day]},
             "sensitivity": {f"sens_{s}": roll.moments(r, m[day, j], days["sensitivity"], 0.5)[0] for j, s in enumerate(q)}}
    rest = [j for j, s in enumerate(q) if s != "kospi"]
    a, b = response_gap(r, m[day], sd, start), response_gap(r, m[day][:, rest], sd, start)
    fixed["gap"] = {f"gap{k}{t}": g[:, i] for t, g in (("", a), ("_no_kospi", b)) for i, k in enumerate((1, 5, 20))}
    fixed["regime"] = {"ust_10y_level": level["ust_10y"].to_numpy(float)[day], "spread_level": level["ust_2y10y"].to_numpy(float)[day],
                       "usd_krw_position": against_past(np.log(level[["usd_krw"]].to_numpy(float)), days["position"], days["position"] // 2)[day, 0]}
    out = {}
    for h in horizons:
        c, s = moves(m, h) / np.sqrt(h), shocks(m, h, days["shock"])
        out[h] = {part: v for part, v in fixed.items()} | {"change": {f"change_{n}": c[day, j] for j, n in enumerate(q)}, "shock": {f"shock_{n}": s[day, j] for j, n in enumerate(q)}}
    return {part: list(v) for part, v in out[horizons[0]].items()}, {h: {n: x for v in p.values() for n, x in v.items()} for h, p in out.items()}
