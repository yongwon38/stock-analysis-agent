"""GL-CHIN test: past-only inputs, Samsung never teaches the common model, day-weighted loss, honest gates.

# REQ: SPEC-§1.2-02, SPEC-§8.1-02, SPEC-§8.1-04, SPEC-§9-05
"""
import dataclasses

import numpy as np
import pytest
import torch

from src.tchin.gl import run as g
from src.tchin.gl.data import choose_peers, own_target, peer_means, trailing
from src.tchin.train.fit_panel import fit_panel
from src.tchin.train.losses import data_loss, weighted_mse
from tests.unit.tchin.test_fit_panel import CPU, FIT, KW, LAYOUT, SEARCH, masks, store


def panel(s, market, refit=False, steps=None, **kw):
    fit, val = masks()
    if refit:
        d = np.arange(len(fit))
        fit = np.column_stack([d + h < SEARCH for h in (1, 5)])
    a, b = (SEARCH, len(fit)) if refit else (FIT, SEARCH)
    return fit_panel(s, market, np.zeros(market.shape, bool), LAYOUT, fit, None if refit else val, a, b,
                     {**KW, "panel_n": 3, "objective": "mse"}, CPU, steps, common=True, exclude=("005930",), **kw)


def same(a, b):
    assert np.array_equal(a.row, b.row) and a.best_step == b.best_step
    at = np.arange(len(a.row))
    np.testing.assert_array_equal(a.forecast(at)[0], b.forecast(at)[0])


def test_samsungs_labels_never_reach_the_common_model():
    s, market = store()
    y = s.y.copy()
    y[s.stock == s.target] = 1e3
    changed = dataclasses.replace(s, y=y)
    same(panel(s, market), panel(changed, market))
    same(panel(s, market, True, [20, 20]), panel(changed, market, True, [20, 20]))


def test_labels_after_the_window_start_do_not_change_the_forecasts():
    s, market = store()
    y = s.y.copy()
    y[s.day >= SEARCH] = 1e3
    same(panel(s, market, True, [20, 20]), panel(dataclasses.replace(s, y=y), market, True, [20, 20]))


def test_a_trained_stock_does_reach_the_common_model():
    s, market = store()
    y = s.y.copy()
    y[(s.stock == s.symbols.index("000001")) & (s.day < FIT)] *= -3
    a, b = (panel(q, market, True, [20, 20]) for q in (s, dataclasses.replace(s, y=y)))
    assert not np.allclose(a.forecast(np.arange(50))[0], b.forecast(np.arange(50))[0])


def test_day_weighted_loss_by_hand():
    y = torch.tensor([[1.0], [3.0], [2.0], [float("nan")]])
    loc, w = torch.zeros(4, 1), torch.tensor([[0.5], [0.5], [1.0], [1.0]])
    expected = ((1 + 9) / 2 + 4) / 2  # two days: mean of the day first, then of the days
    assert weighted_mse(y, loc, w).item() == pytest.approx(expected)
    dist = type("D", (), {"loc": loc})()
    assert data_loss(y, dist, torch.tensor([1.0]), "mse", row_weight=w).item() == pytest.approx(expected)


def test_labels_end_before_the_next_segment():
    n, start, search = 100, 80, 20
    for purge in (21, 1):
        m = {k: v[:, 0] for k, v in g.label_masks(n, start, search, [purge]).items()}
        assert np.flatnonzero(m["fit"]).max() + purge == start - search - 1
        assert np.flatnonzero(m["refit"]).max() + purge == start - 1
        if m["search"].any():
            assert np.flatnonzero(m["search"]).min() == start - search and np.flatnonzero(m["search"]).max() + purge == start - 1


def test_peers_use_only_returns_before_the_year():
    rng, years = np.random.default_rng(0), np.repeat([2010, 2011], 60)
    f = rng.standard_normal((120, 2))
    ret = np.column_stack([f[:, 0], f[:, 0] + 0.1 * rng.standard_normal(120), f[:, 1], f[:, 1] + 0.1 * rng.standard_normal(120)])
    pool = {2011: np.ones(4, bool)}
    w = choose_peers(ret, years, pool, 1, 60, 30)[2011]
    np.testing.assert_array_equal(w.argmax(1), [1, 0, 3, 2])
    later = ret.copy()
    later[60:] = rng.standard_normal((60, 4))
    np.testing.assert_array_equal(choose_peers(later, years, pool, 1, 60, 30)[2011], w)


def test_peer_mean_skips_missing_values_and_the_stock_itself():
    x = np.array([[1.0, 2.0, np.nan, 5.0]])
    w = {2011: 1.0 - np.eye(4)}
    np.testing.assert_allclose(peer_means(x, w, np.array([2011])), [[3.5, 3.0, 8 / 3, 1.5]])


def test_trailing_means_stay_inside_a_stock_and_in_the_past():
    x = np.arange(8.0)[:, None]
    a = trailing(x, np.array([0, 4, 8]), [1, 2])
    np.testing.assert_allclose(a[4:, 1], [4, 4.5, 5.5, 6.5])
    x2 = x.copy()
    x2[6:] = 99
    np.testing.assert_array_equal(trailing(x2, np.array([0, 4, 8]), [1, 2])[:6], a[:6])


def test_own_target_is_in_units_of_past_volatility():
    np.testing.assert_allclose(own_target(np.array([[0.02, 0.4]]), np.array([0.01]), [1, 4], 5.0), [[2.0, 5.0]])


def test_equal_forecasts_count_as_zero_rank_correlation():
    y = np.tile(np.arange(6.0), (3, 1))
    y[2, 2:] = np.nan
    np.testing.assert_allclose(g.daily_ic(np.array([np.arange(6.0), np.ones(6), np.arange(6.0)]), y), [1, 0, np.nan])


def test_all_three_conditions_are_needed():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.05, 2000)
    ic = {"ridge": r, "lgbm": r, "chin_main": r, "chin": r + 0.05}
    assert g.judge(ic, 1000)["passes"]
    assert not g.judge({**ic, "chin_main": r + 0.06}, 1000)["passes"]
    late = np.where(np.arange(2000) < 1000, -0.01, 0.2)
    v = g.judge({**ic, "chin": r + late}, 1000)
    assert not v["both_halves"] and not v["passes"]


def test_real_run_refuses_without_the_synthetic_gates(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "OUT", tmp_path)
    monkeypatch.setattr(g, "load", lambda cfg: pytest.fail("data must not be read"))
    assert g.main([]) == 1
    import json
    ok = {"verdict": {"passes": False}, "config_sha256": g.mf.sha256_lf(g.CONFIG)}
    (tmp_path / "synthetic.json").write_text(json.dumps(ok), encoding="utf-8")
    assert g.main([]) == 1
    (tmp_path / "synthetic.json").write_text(json.dumps({"verdict": {"passes": True}, "config_sha256": "old"}), encoding="utf-8")
    assert g.main([]) == 1


def test_the_configuration_never_reaches_the_locked_period():
    cfg = g.rr.load_config(g.CONFIG)
    assert cfg["exclude"] == ["005930"] and cfg["synthetic"]["draws"] == [1]
    assert cfg["snapshot"] == "s0_v4"  # ends on 2024-12-18; main() asserts it again on the loaded dates
