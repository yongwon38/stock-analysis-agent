"""Walk-forward folds (train -> internal search -> confirm), label expiry masks, P lock guard."""
# REQ: SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-03, SPEC-§8.1-04, PAPER-§7.2-02, PAPER-§7.2-03, SPEC-§1.2-08
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.tchin.config import SplitsConfig


class PLockViolation(Exception):
    """A date on or after p_start (confirmation period P) was used before P is unlocked."""


@dataclass(frozen=True)
class Fold:
    fold_id: int
    train: pd.DatetimeIndex
    search: pd.DatetimeIndex
    confirm: pd.DatetimeIndex


def assert_pre_p(dates: pd.DatetimeIndex, cfg: SplitsConfig) -> None:
    # REQ: SPEC-§8.1-04, PAPER-§7.2-02
    p_start = pd.Timestamp(cfg.p_start)
    if len(dates) and pd.DatetimeIndex(dates).max() >= p_start:
        raise PLockViolation(f"dates reach P (>= {p_start.date()}): max={pd.DatetimeIndex(dates).max()}")


def label_mask(dates: pd.DatetimeIndex, h: int, cutoff: pd.Timestamp) -> np.ndarray:
    """True at position i iff dates[i+h] exists and ends strictly before cutoff.

    h counts trading days (positions in `dates`). Labels running past the end of `dates`
    are immature and unobserved (False).
    """
    # REQ: SPEC-§8.1-02, SPEC-§8.1-03, PAPER-§7.2-03, SPEC-§1.2-08
    dates = pd.DatetimeIndex(dates)
    n = len(dates)
    mask = np.zeros(n, dtype=bool)
    if h < n:
        mask[: n - h] = np.asarray(dates[h:] < pd.Timestamp(cutoff))
    return mask


def make_folds(dates: pd.DatetimeIndex, cfg: SplitsConfig) -> list[Fold]:
    """Expanding train -> search -> confirm, anchored backward from P, stepping back by step_days."""
    # REQ: SPEC-§8.1-01, SPEC-§8.1-04, PAPER-§7.2-02
    dates = pd.DatetimeIndex(dates)
    n_pre = int((dates < pd.Timestamp(cfg.p_start)).sum())  # dates sorted; pre-P prefix
    folds: list[Fold] = []
    end = n_pre
    while True:
        c0 = end - cfg.confirm_days
        s0 = c0 - cfg.search_days
        if s0 < cfg.min_train_days:
            break
        fold = Fold(0, dates[:s0], dates[s0:c0], dates[c0:end])
        for seg in (fold.train, fold.search, fold.confirm):
            assert_pre_p(seg, cfg)
        folds.append(fold)
        end -= cfg.step_days
    folds.reverse()
    return [Fold(i, f.train, f.search, f.confirm) for i, f in enumerate(folds)]


def segment_masks(fold: Fold, dates: pd.DatetimeIndex, h: int, cfg: SplitsConfig) -> dict[str, np.ndarray]:
    """Per-segment usable-sample masks over `dates` for horizon h.

    Each segment keeps only samples whose label ends before the next segment's start
    (confirm: before p_start) and before p_start.
    """
    # REQ: SPEC-§8.1-02, SPEC-§8.1-03, PAPER-§7.2-03
    dates = pd.DatetimeIndex(dates)
    p_mask = label_mask(dates, h, pd.Timestamp(cfg.p_start))
    cutoffs = {
        "train": (fold.train, fold.search[0]),
        "search": (fold.search, fold.confirm[0]),
        "confirm": (fold.confirm, pd.Timestamp(cfg.p_start)),
    }
    out: dict[str, np.ndarray] = {}
    for name, (seg, cutoff) in cutoffs.items():
        out[name] = np.asarray(dates.isin(seg)) & label_mask(dates, h, cutoff) & p_mask
    return out
