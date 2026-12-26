"""Session labels, the two information cutoffs and the lag inputs. Row t is the origin: the close of day t.

Every input column of row t is known at the stated cutoff; every label says how many days pass until it is known.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import lfilter

from src.tchin.data.dataset import _sha256_file
from src.tchin.evaluation.backtest import load_prices
from src.tchin.ra import run as rr
from src.tchin.ra.shortcuts import SECTOR, rolling, shortcuts

CONFIG = Path("configs/stdf_net.yaml")
PREOPEN_WIDE = {"nvda": "us_nvda_close__ret", "mu": "us_mu_close__ret", "smh": "us_smh_close__ret", "soxx": "us_soxx_close__ret",
                "sp500": "index_sp500_close__ret", "nasdaq100": "index_nasdaq100_close__ret", "vix": "index_vix_close__ret"}


def session_targets(open_: np.ndarray, close: np.ndarray) -> dict[str, np.ndarray]:
    """O(n), close-t origin; missing/invalid prices remain NaN."""
    # REQ: STDF-SPEC-§12.2 (the example of the spec, unchanged)
    if open_.ndim != 1 or close.shape != open_.shape:
        raise ValueError("Expected matched 1D session arrays")
    n = open_.size
    o = np.full(n, np.nan)
    c = np.full(n, np.nan)
    np.log(open_, out=o, where=np.isfinite(open_) & (open_ > 0))
    np.log(close, out=c, where=np.isfinite(close) & (close > 0))
    nret, dret, cc, oo = (np.full(n, np.nan) for _ in range(4))
    nret[:-1] = o[1:] - c[:-1]
    dret[:-1] = c[1:] - o[1:]
    cc[:-1] = c[1:] - c[:-1]
    oo[:-2] = o[2:] - o[1:-1]
    return {"N": nret, "D": dret, "CC": cc, "OO": oo}


def seen(frame: pd.DataFrame, col: str) -> np.ndarray:
    """A return column with NaN on masked rows: a missing return is never a zero return."""
    # REQ: STDF-SPEC-§3
    x = frame[col].to_numpy(float).copy()
    if col + "__mask" in frame:
        x[frame[col + "__mask"].to_numpy(float) > 0] = np.nan
    return x


def next_us(x: np.ndarray) -> np.ndarray:
    """What the point-in-time table shows on row t+1 for a US series: sessions dated before day t+1.

    The last of them closes at 05:00 or 06:00 KST of day t+1, before the 08:20 cutoff; the last row has none yet.
    """
    # REQ: STDF-SPEC-§2.2 (F^P_{t+1})
    return np.append(x[1:], np.nan)


def basis(bins: list[list[int]] | None = None, half_lives: list[int] | None = None, length: int = 60) -> np.ndarray:
    """[K, L] weights B_k(l): non-overlapping windows, or lag 0, lag 1 and exponential averages."""
    # REQ: STDF-SPEC-§5.1
    if half_lives is None:
        out = np.zeros((len(bins), bins[-1][1] + 1))
        for k, (a, b) in enumerate(bins):
            out[k, a:b + 1] = 1.0
        return out
    lag = np.arange(length)
    return np.stack([lag == 0, lag == 1, *(2.0 ** (-lag / h) for h in half_lives)]).astype(float)


def lag_inputs(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """u [n, p, K] = sum_l B_k(l) M x / sum_l |B_k(l)| M; NaN when nothing in the window was observed."""
    ok = np.isfinite(x).astype(float)
    val = np.where(ok > 0, x, 0.0)
    out = np.empty((*x.shape, len(b)))
    for k, w in enumerate(b):
        den = lfilter(np.abs(w), 1.0, ok, axis=0)
        num = lfilter(w, 1.0, val, axis=0)
        out[:, :, k] = np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan)
    return out


@dataclass
class Data:
    cfg: dict
    rc: dict
    frame: pd.DataFrame
    dates: pd.DatetimeIndex
    px: pd.DataFrame
    y: dict[str, np.ndarray]           # CC, N, D, OO (one day) and h5, h20, h60, h120
    x: dict[str, np.ndarray]           # input sets of the R0 procedure, raw units
    names: dict[str, list[str]]
    series: dict[str, np.ndarray]      # the 26 daily series, NaN when missing
    first_test: int
    sha256: str
    extra: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.dates)

    @property
    def first_block(self) -> int:
        return self.first_test - self.cfg["grid"]["warm_blocks"] * self.cfg["grid"]["step"]

    @property
    def hr(self) -> dict:
        """The configuration in the layout of src/tchin/hr/core.py."""
        g = self.cfg["grid"]
        return self.cfg | {"grid": g | {"first_block": self.first_block, "first_test": self.first_test}}

    @property
    def starts(self) -> list[int]:
        return list(range(self.first_block, self.n, self.cfg["grid"]["step"]))


def load(snapshot: str | None = None, config: Path = CONFIG) -> Data:
    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    rc = rr.load_config(Path(cfg["r0_config"]))
    name = snapshot or cfg["snapshot"]
    path = Path("data/clean") / name / "dataset.parquet"
    from src.tchin.config import load_splits

    p_start = pd.Timestamp(load_splits().p_start)
    frame = pd.read_parquet(path)
    # REQ: SPEC-§8.1-04 — the locked period is cut before anything else touches the rows
    frame = frame[frame["trade_date"] < p_start].reset_index(drop=True)
    dates = pd.DatetimeIndex(frame["trade_date"])
    px = load_prices(path.parent, str(p_start.date())).reindex(dates)
    traded = frame["origin_traded"].to_numpy(bool)
    y = session_targets(px["open"].to_numpy(float), px["close"].where(traded).to_numpy(float))
    y |= {f"h{h}": np.where(np.arange(len(frame)) + h < len(frame), frame[f"y_h{h}"].to_numpy(float), np.nan) for h in (5, 20, 60, 120)}
    cols = [c for c in frame.columns if c not in ("trade_date", "origin_traded") and not c.startswith("y_h")]
    r0 = shortcuts(frame, cols)
    x, names = {"close": r0.to_numpy(float)}, {"close": list(r0.columns)}
    sox = next_us(seen(frame, SECTOR))
    pre = r0.assign(**{f"sector_{w}d": np.append(r0[f"sector_{w}d"].to_numpy()[1:], np.nan) for w in (1, 5, 20)})
    assert np.array_equal(pre["sector_1d"].to_numpy(), rolling(sox, 1, "sum", 1), equal_nan=True)
    x["preopen"], names["preopen"] = pre.to_numpy(float), names["close"]
    wide = {k: seen(frame, c) for k, c in PREOPEN_WIDE.items()}
    x["close_wide"] = np.column_stack([x["close"], *wide.values()])
    x["preopen_wide"] = np.column_stack([x["preopen"], *(next_us(w) for w in wide.values())])
    names["close_wide"] = names["preopen_wide"] = [*names["close"], *wide]
    first = int(dates.searchsorted(pd.Timestamp(cfg["grid"]["first_test_date"])))
    if dates[first] != pd.Timestamp(cfg["grid"]["first_test_date"]):
        raise ValueError("the first test day is not a trading day of the snapshot")
    return Data(cfg, rc, frame, dates, px, y, x, names, {k: seen(frame, c) for k, c in rc["series"].items()}, first, _sha256_file(path))
