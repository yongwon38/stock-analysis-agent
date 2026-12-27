"""The look at 2025-2026: opened only by the files that say so, old rows unchanged, windows simply continued."""
# REQ: SPEC-§8.1-04, SPEC-§1.2-05
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tchin.config import load_splits
from src.tchin.data.panel_extend import extend
from src.tchin.gl.view import money, score, window_fold
from src.tchin.train.walk_forward import make_folds


def test_only_the_view_files_open_the_locked_period():
    assert str(load_splits().p_start) == "2024-12-19"
    a, b = (yaml.safe_load(Path(f"configs/{n}.yaml").read_text(encoding="utf-8")) for n in ("splits", "splits_view"))
    assert {k: v for k, v in a.items() if k != "p_start"} == {k: v for k, v in b.items() if k != "p_start"}
    named = {p.name for p in Path("configs").glob("*.yaml") if "splits_view" in p.read_text(encoding="utf-8")}
    assert named == {"p_view.yaml", "ra_tchin_g22_view.yaml", "ra_tchin_g13_view.yaml"}


def test_the_view_copies_differ_from_the_judged_rules_only_in_the_data():
    a, b = (yaml.safe_load(Path(f"configs/{n}.yaml").read_text(encoding="utf-8")) for n in ("gl_chin", "gl_chin_view"))
    assert {k for k in a | b if a.get(k) != b.get(k)} == {"raw", "clean", "panel", "snapshot", "series_config"}


def test_windows_continue_the_saved_ones():
    dates = pd.bdate_range("2000-01-03", periods=3700)
    cfg = load_splits()
    cfg = type(cfg)(**{**cfg.__dict__, "p_start": dates[3500].date()})
    folds = make_folds(dates[:3500], cfg)
    w = {"first_test": len(folds[0].train) + 250, "step": 250, "search": 250}
    for k, f in enumerate(folds):
        g = window_fold(dates, k, w)
        assert g.train.equals(f.train) and g.search.equals(f.search) and g.confirm.equals(f.confirm)
    late = window_fold(dates, len(folds), w)
    assert late.confirm[0] == dates[3500] and len(late.confirm) == 200


def _naver(days, close, volume):
    return pd.DataFrame({"trade_date": days, "open": close, "high": close, "low": close, "close": close, "volume": volume})


def _old(n):
    f = n.assign(symbol="000001", adj_close=1.0, dividend=0.0, split=0.0, source="yahoo", available_at=n["trade_date"].dt.tz_localize("Asia/Seoul") + pd.Timedelta(hours=18))
    return f


def test_later_rows_take_the_scale_of_the_old_rows():
    days = pd.bdate_range("2024-12-02", periods=20)
    close = np.linspace(100.0, 119.0, 20)
    old = _old(_naver(days[:15], close[:15], np.full(15, 1000.0)))
    new, what = extend(old, _naver(days, close / 5, np.full(20, 5000.0)))  # restated for a later 5-for-1 split
    assert what == "scaled" and len(new) == 20
    pd.testing.assert_frame_equal(new.iloc[:15], old)
    np.testing.assert_allclose(new["close"], close)
    np.testing.assert_allclose(new["volume"], 1000.0)


def test_a_stock_halted_on_all_common_days_keeps_its_price_level():
    days = pd.bdate_range("2024-12-02", periods=6)
    n = _naver(days, np.array([50.0] * 5 + [4.0]), np.array([0.0] * 5 + [900.0]))
    n.loc[:4, ["open", "high", "low"]] = 0.0
    new, what = extend(_old(_naver(days[:4], np.full(4, 100.0), np.zeros(4))), n)
    assert what == "scaled_on_halted_days"
    assert new["close"].tolist()[-2:] == [100.0, 8.0] and new["open"].iloc[-2] == 100.0


def test_scores_and_money():
    y = np.tile([0.01, -0.01], 60)
    s = score(y, y, np.zeros(120), np.zeros(120), 1)
    assert s["r2"] == 1 and s["up_precision"] == 1 and s["down_precision"] == 1 and s["up_share"] == 0.5 and np.isclose(s["vs_r0"], 1)
    days = pd.bdate_range("2025-01-02", periods=5)
    px = pd.DataFrame({"open": [100.0, 100, 110, 110, 110], "close": [100.0, 110, 110, 110, 110]}, days)
    t = money({"a": np.array([0.01, -0.01, 0, 0, np.nan]), "b": np.zeros(5)}, np.array([0.1, 0, 0, 0, np.nan]), px, 0.0).set_index("model")
    assert np.isclose(t.loc["a", "final_krw"], 1.1e7) and t.loc["b", "final_krw"] == 1e7 and t.loc["a", "buys"] == 1
