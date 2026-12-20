import numpy as np
import pandas as pd
import pytest

from src.tchin.config import SplitsConfig, load_splits
from src.tchin.train.walk_forward import (
    PLockViolation, assert_pre_p, label_mask, make_folds, segment_masks,
)

CFG = SplitsConfig(p_start=pd.Timestamp("2024-12-19").date(), horizons=(1, 5, 20, 60, 120),
                   min_train_days=1500, search_days=250, confirm_days=250, step_days=250)
DATES = pd.bdate_range("2000-01-04", "2026-12-18")


def test_no_fold_touches_p():
    folds = make_folds(DATES, CFG)
    assert folds
    for f in folds:
        for seg in (f.train, f.search, f.confirm):
            assert seg.max() < pd.Timestamp("2024-12-19")


def test_label_crossing_p_excluded():
    i = DATES.get_loc(pd.Timestamp("2024-10-01"))
    assert DATES[i + 120] >= pd.Timestamp("2024-12-19")
    assert not label_mask(DATES, 120, pd.Timestamp("2024-12-19"))[i]


def test_purge_between_train_and_search():
    f = make_folds(DATES, CFG)[0]
    m = label_mask(DATES, 60, f.search[0])
    last60 = DATES.get_indexer(f.train[-60:])
    assert not m[last60].any()
    assert m[DATES.get_loc(f.train[-61])]


def test_assert_pre_p_raises():
    with pytest.raises(PLockViolation):
        assert_pre_p(pd.DatetimeIndex(["2024-12-18", "2024-12-19"]), CFG)
    assert_pre_p(pd.DatetimeIndex(["2024-12-18"]), CFG)


def test_folds_expanding_and_ordered():
    folds = make_folds(DATES, CFG)
    assert [f.fold_id for f in folds] == list(range(len(folds)))
    for a, b in zip(folds, folds[1:]):
        assert b.confirm[0] > a.confirm[0]
        assert len(b.train) == len(a.train) + CFG.step_days
        assert b.train[:len(a.train)].equals(a.train)
    assert all(len(f.train) >= CFG.min_train_days for f in folds)
    pre = DATES[DATES < pd.Timestamp(CFG.p_start)]
    assert folds[-1].confirm[-1] == pre[-1]


def test_immature_label_at_end_is_false():
    m = label_mask(DATES, 5, pd.Timestamp("2100-01-01"))
    assert m[:-5].all() and not m[-5:].any()


def test_segment_masks_label_end_before_cutoff_and_p():
    p = pd.Timestamp(CFG.p_start)
    for f in make_folds(DATES, CFG):
        cut = {"train": f.search[0], "search": f.confirm[0], "confirm": p}
        for h in CFG.horizons:
            masks = segment_masks(f, DATES, h, CFG)
            for name, m in masks.items():
                idx = np.flatnonzero(m)
                assert len(idx)
                assert (DATES[idx + h] < cut[name]).all()
                assert (DATES[idx + h] < p).all()


def test_segments_disjoint():
    for f in make_folds(DATES, CFG):
        assert not f.train.intersection(f.search).size
        assert not f.train.intersection(f.confirm).size
        assert not f.search.intersection(f.confirm).size
        assert f.train[-1] < f.search[0] <= f.search[-1] < f.confirm[0]
