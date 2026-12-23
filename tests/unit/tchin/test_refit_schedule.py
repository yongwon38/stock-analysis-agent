"""Refit schedules: pieces cover the confirm segment and never see labels that end on or after their start.

# REQ: SPEC-§8.1-02, SPEC-§8.1-03, PAPER-§7.2-03, SPEC-§9-05
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

from src.tchin.config import load_splits
from src.tchin.train import run_p0 as rp


def _setup():
    cfg = load_splits(rp.DEFAULT_SPLITS)
    dates = pd.bdate_range(end="2024-12-18", periods=2300)
    folds = rp.plan_folds(dates, cfg)
    frame = pd.DataFrame({f"y_h{h}": np.zeros(len(dates)) for h in cfg.horizons})
    return SimpleNamespace(cfg=cfg, dates=dates, frame=frame), folds


def test_pieces_cover_confirm_once_and_grow_the_fitting_rows():
    _, folds = _setup()
    f = folds[-1]
    assert rp.sub_folds(f, 0) == [f]
    for days, n in ((60, 5), (20, 13)):
        subs = rp.sub_folds(f, days)
        assert len(subs) == n
        assert subs[0].confirm.append([s.confirm for s in subs[1:]]).equals(f.confirm)
        for s in subs:
            assert s.train.equals(f.train) and s.search[-1] < s.confirm[0]
            assert len(s.search) + len(s.confirm) <= len(f.search) + len(f.confirm)
        assert len(subs[1].search) == len(f.search) + days


def test_refit_labels_end_before_the_piece_starts():
    ctx, folds = _setup()
    for h in ctx.cfg.horizons:
        for s in rp.sub_folds(folds[0], 20):
            last = np.flatnonzero(rp.refit_mask(ctx, s, h)).max()
            start = ctx.dates.get_loc(s.confirm[0])
            assert last + h == start - 1  # the newest label ends the day before; nothing newer, nothing wasted


def test_refit_config_copies_the_grids():
    def grid(name, model):
        return yaml.safe_load((rp.REPO_ROOT / "configs" / name).read_text("utf-8"))["models"][model]
    assert grid("refit.yaml", "elastic_net") == grid("baseline.yaml", "elastic_net")
    assert grid("refit.yaml", "tchin_p1") == grid("pure.yaml", "tchin_p1")
