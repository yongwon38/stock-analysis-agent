import dataclasses
from datetime import date

import pytest

from src.tchin.config import H, load_splits


def test_splits_lock_values():
    cfg = load_splits()
    assert cfg.p_start == date(2024, 12, 19)
    assert cfg.horizons == (1, 5, 20, 60, 120)
    assert cfg.horizons == H


def test_splits_config_is_frozen():
    cfg = load_splits()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.p_start = date(2030, 1, 1)
