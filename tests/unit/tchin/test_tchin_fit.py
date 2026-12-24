"""T-CHIN training loop and its place in the walk-forward runner.

# REQ: SPEC-§1.2-02, SPEC-§1.2-06, SPEC-§8.1-02, SPEC-§9-06, SPEC-§2.1-08, SPEC-§9-02
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.tchin.models.baselines import load_baseline_config
from src.tchin.train.fit import fit_tchin, split_params
from tests.test_basis import toy

PURE = Path(__file__).resolve().parents[3] / "configs" / "pure.yaml"
CPU = torch.device("cpu")
SMALL = {"lookback": 20, "q": 8, "rank": 4, "lr": 3e-3, "batch_size": 64, "val_every": 10, "patience": 10,
         "max_steps": 1000, "lambda_h": 1e-3, "lambda_2": 1e-3, "lambda_l": 1e-4, "lambda_g": 1e-3}


def data(n=1500, n_fit=900):
    X, miss, layout = toy(n)
    X, miss = X.numpy().astype(np.float32), miss.numpy()
    rng = np.random.default_rng(3)
    recent = np.convolve(X[:, 2], np.ones(5) / 5**0.5)[:n]
    y = np.column_stack([recent * X[:, 3], 0.5 * recent * X[:, 3]]) + 0.5 * rng.standard_normal((n, 2))
    fit, val = np.full_like(y, np.nan), np.full_like(y, np.nan)
    fit[:n_fit], val[n_fit : n_fit + 300] = y[:n_fit], y[n_fit : n_fit + 300]
    return X, miss, layout, y, fit, val


def run(X, miss, layout, fit, val, **kw):
    return fit_tchin(X, miss, np.flatnonzero(np.isfinite(fit).any(axis=1)), fit, val, layout, {**SMALL, **kw}, CPU)


def test_pairs_learn_a_planted_lagged_interaction_and_additive_does_not():
    X, miss, layout, y, fit, val = data(4600, 4000)  # the best possible R2 is about 0.8
    test = slice(4300, 4600)
    r2 = {}
    for name, kw in {"p1": {"pairs": False}, "p2": {}, "p3": {"gate": "signed"}}.items():
        loc, scale, df = run(X, miss, layout, fit, val, patience=20, **kw).forecast()
        assert np.isfinite(loc[test]).all() and (scale[test] > 0).all() and (df > 2).all()
        r2[name] = 1 - ((y - loc)[test, 0] ** 2).mean() / y[test, 0].var()
    assert r2["p1"] < 0.1 and r2["p2"] > 0.5 and r2["p3"] > 0.5, r2


def test_future_rows_never_change_the_fit_or_earlier_forecasts():
    X, miss, layout, _, fit, val = data()
    X2 = X.copy()
    X2[1200:] = 2.5
    kw = {"gate": "signed", "max_steps": 40}
    a, b = (run(x, miss, layout, fit, None, **kw).forecast() for x in (X, X2))
    np.testing.assert_array_equal(a[0][:1200], b[0][:1200])
    np.testing.assert_array_equal(a[2], b[2])
    assert not np.array_equal(a[0][1200:], b[0][1200:])


def test_same_seed_same_forecast_and_refit_runs_the_given_steps():
    X, miss, layout, _, fit, val = data()
    a, b = (run(X, miss, layout, fit, val, max_steps=30).forecast()[0] for _ in range(2))
    np.testing.assert_array_equal(a, b)
    refit = run(X, miss, layout, fit, None, max_steps=7)
    assert refit.best_step == [7, 7] and refit.steps_run == 7
    base = run(X, miss, layout, fit, None, max_steps=0)  # zero steps: the unconditional distribution
    assert np.nanstd(base.forecast()[0], axis=0).max() < 1e-9


def test_each_horizon_keeps_the_parameters_of_its_own_best_step():
    X, miss, layout, _, fit, val = data()
    val[:, 1] = np.where(np.isfinite(val[:, 1]), -3 * val[:, 1], np.nan)  # what is learned hurts horizon 1 only
    both = run(X, miss, layout, fit, val, patience=5, max_steps=300)
    curve = np.array(both.val_curve)
    assert both.best_step[0] > both.best_step[1]
    assert curve[both.best_step[0] // 10, 0] == curve[:, 0].min()
    refit = fit_tchin(X, miss, np.arange(900), fit, None, layout, SMALL, CPU, [12, 4])
    assert refit.steps_run == 12 and set(refit.states) == {12, 4}
    loc, scale, df = refit.forecast()
    for h, n in enumerate((12, 4)):  # the same numbers as a run that ends at that step
        one = run(X, miss, layout, fit, None, max_steps=n).forecast()
        np.testing.assert_array_equal(loc[:, h], one[0][:, h])
        np.testing.assert_array_equal(scale[:, h], one[1][:, h])
        assert df[h] == one[2][h]


def test_pure_config_covers_the_spec_search_values():
    models = load_baseline_config(PURE).models
    for m in ("tchin_p1", "tchin_p2", "tchin_p3"):
        parsed = [split_params(c) for c in models[m]]
        assert (parsed[0][0].lookback, parsed[0][0].q, parsed[0][1].rank) == (120, 8, 8)
        assert {t.lookback for t, _, _ in parsed} == {60, 120, 250}
        assert {t.q for t, _, _ in parsed} == {4, 8, 16} == {c.rank for _, c, _ in parsed}
        assert all(32 <= t.batch_size <= 128 and t.seed == 0 for t, _, _ in parsed)
        assert {c.pairs for _, c, _ in parsed} == {m != "tchin_p1"}
        assert {c.gate for _, c, _ in parsed} == {"signed" if m == "tchin_p3" else "none"}
    with pytest.raises(ValueError, match="unknown"):
        split_params({"looback": 60})
