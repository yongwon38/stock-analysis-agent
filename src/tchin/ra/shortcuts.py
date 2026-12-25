"""The exact shortcuts z and their fitted scaling (RA-SPEC §3), without torch: the daily job uses them too."""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "kr_005930_close__ret"
SECTOR, MARKET = "index_sox_close__ret", "index_kospi_close__ret"


def rolling(x: np.ndarray, w: int, how: str, min_obs: int) -> np.ndarray:
    r = pd.Series(x).rolling(w, min_periods=min_obs)
    return (r.sum() if how == "sum" else r.std(ddof=0)).to_numpy()


def shortcuts(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Exact lags and statistics in raw units; a missing return stays missing, never a zero return."""
    def obs(col):
        x = frame[col].to_numpy(float).copy()
        if col + "__mask" in columns:
            x[frame[col + "__mask"].to_numpy(float) > 0] = np.nan
        return x

    r = obs(TARGET)
    out = {f"ret_lag{k}": pd.Series(r).shift(k).to_numpy() for k in range(5)}
    out |= {f"ret_{w}d": rolling(r, w, "sum", 1) for w in (1, 5, 20)}
    out |= {f"vol_{w}d": rolling(r, w, "std", 3) for w in (5, 20)}
    for name, col in (("sector", SECTOR), ("market", MARKET)):
        out |= {f"{name}_{w}d": rolling(obs(col), w, "sum", 1) for w in (1, 5, 20)}
    out = pd.DataFrame(out)
    return out.drop(columns="ret_1d")  # identical to ret_lag0


def fit_scaler(x: np.ndarray, fit: slice) -> dict[str, np.ndarray]:
    """Winsor points (0.5/99.5%), mean and sd of the fitting rows."""
    lo, hi = np.nanquantile(x[fit], [0.005, 0.995], axis=0)
    y = np.clip(x[fit], lo, hi)
    sd = np.nanstd(y, axis=0)
    return {"lo": lo, "hi": hi, "mean": np.nanmean(y, axis=0), "sd": np.where(sd > 1e-12, sd, 1.0)}


def apply_scaler(x: np.ndarray, s: dict) -> np.ndarray:
    return np.nan_to_num((np.clip(x, s["lo"], s["hi"]) - s["mean"]) / s["sd"], nan=0.0)


def standardize(x: np.ndarray, fit: slice) -> np.ndarray:
    """Winsorize, scale and impute with statistics of the fitting rows."""
    return apply_scaler(x, fit_scaler(x, fit))


def anchor(y: np.ndarray, h: int, min_labels: int = 250, window: int | None = None) -> np.ndarray:
    """m_t = mean of y_s with s + h <= t (expanding, or the last ``window`` such labels); NaN until ``min_labels``."""
    # REQ: RA-SPEC-§4 — the training target uses only the baseline that was known on day t
    known = pd.Series(y).shift(h)
    r = known.expanding(min_labels) if window is None else known.rolling(window, min_periods=min_labels)
    return r.mean().to_numpy()
