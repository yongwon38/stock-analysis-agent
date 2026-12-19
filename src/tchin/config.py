"""Locked split configuration for S0 experiments."""
# REQ: SPEC-§8.1-01, SPEC-§8.1-04
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

H: tuple[int, ...] = (1, 5, 20, 60, 120)


@dataclass(frozen=True)
class SplitsConfig:
    p_start: date
    horizons: tuple[int, ...]
    min_train_days: int
    search_days: int
    confirm_days: int
    step_days: int


def load_splits(path: str | Path = "configs/splits.yaml") -> SplitsConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    p_start = raw["p_start"]
    if not isinstance(p_start, date):
        p_start = date.fromisoformat(str(p_start))
    return SplitsConfig(
        p_start=p_start,
        horizons=tuple(int(h) for h in raw["horizons"]),
        min_train_days=int(raw["min_train_days"]),
        search_days=int(raw["search_days"]),
        confirm_days=int(raw["confirm_days"]),
        step_days=int(raw["step_days"]),
    )
