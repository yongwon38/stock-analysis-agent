"""Temporal basis: completeness, centering, past-only, fold isolation, variable identity.

# REQ: SPEC-§9-01, PAPER-§8.2-05 (기저 완전성, cache), SPEC-§2.1-01~08, SPEC-§1.2-06, SPEC-§2.3-03
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.tchin.model.regime import context_mask
from src.tchin.model.temporal_basis import (
    GroupLayout,
    TemporalBasis,
    bspline,
    lag_basis,
    lag_knots,
    load_layout,
)

ROOT = Path(__file__).resolve().parents[1]


def toy(n=400, seed=0, dtype=torch.float64):
    """4 groups; features 0,1 -> g0 (value, mask), 2 -> g1, 3 -> g2, 4 -> g3."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 5))
    X[:, 1] = rng.random(n) < 0.1
    miss = np.zeros((n, 5), bool)
    miss[:, 0] = X[:, 1] == 1
    X[miss] = 0.0
    layout = GroupLayout(("a", "b", "c", "e"), np.array([0, 0, 1, 2, 3]), np.array([True, False, True, True, True]),
                         (2, 3), {0: frozenset({0, 2}), 1: frozenset({1}), 2: frozenset({2}), 3: frozenset({3})})
    return torch.tensor(X, dtype=dtype), torch.tensor(miss), layout


def test_bspline_partition_of_unity_and_closed_right_end():
    t = torch.tensor([0, 0, 0, 0, 0.3, 0.7, 1, 1, 1, 1], dtype=torch.float64)
    b = bspline(torch.linspace(-0.5, 1.5, 101, dtype=torch.float64), t, 3)
    assert b.shape == (101, 6)
    assert torch.allclose(b.sum(-1), torch.ones(101, dtype=torch.float64))
    assert (b >= 0).all() and b[-1, -1] == 1.0


@pytest.mark.parametrize("lookback", [60, 120, 250])
@pytest.mark.parametrize("q", [4, 8, 16])
def test_lag_basis_covers_the_scale_ranges(lookback, q):
    knots, _ = lag_knots(lookback, q)
    assert {5, 20} <= set(knots)  # SPEC-§2.1-07
    psi, _ = lag_basis(lookback, q)
    assert psi.shape == (lookback, q)
    assert torch.allclose(psi.norm(dim=0), torch.ones(q, dtype=torch.float64))
    assert torch.linalg.matrix_rank(psi) == q


def test_z_is_centered_on_the_path_reference_and_zero_when_missing():
    X, miss, layout = toy()
    rows = torch.arange(300)
    basis, z = TemporalBasis.fit(X, miss, rows, layout, 30, 8)
    assert z[29:300].mean(0).abs().max() < 1e-10
    assert torch.isnan(z[:29]).all() and torch.isfinite(z[29:]).all()
    value_cols = basis.column_feature == 0
    assert (basis.day_values(X, miss)[miss[:, 0]][:, value_cols] == 0).all()


def test_fit_ignores_rows_outside_the_fitting_rows():
    X, miss, layout = toy()
    rows = torch.arange(250)
    _, z = TemporalBasis.fit(X, miss, rows, layout, 30, 8)
    X2 = X.clone()
    X2[250:] = 50.0  # REQ: SPEC-§1.2-06
    _, z2 = TemporalBasis.fit(X2, miss, rows, layout, 30, 8)
    assert torch.equal(z[29:250], z2[29:250])


def test_a_series_that_starts_after_the_fit_stays_in_the_fitted_range():
    X, miss, layout = toy()
    j = int(torch.nonzero(~torch.as_tensor(layout.is_value))[0])  # a linear (mask or age) column
    X[:, j], miss[:, j] = 1.0, False
    X[100:102, j] = 0.0  # almost constant while fitting
    X[300:, j] = 0.0     # then changed for good
    basis, z = TemporalBasis.fit(X, miss, torch.arange(300), layout, 30, 8)
    raw = (basis._convolve(basis.day_values(X, miss)) - basis.z_mean) / basis.z_scale
    col = basis.column_feature == j
    top = z[29:300].abs().max()
    assert raw[330:, col].abs().max() > 2 * raw[29:300, col].abs().max()
    assert z[300:].abs().max() <= top
    assert torch.equal(z[29:300], raw[29:300])  # fitting rows are untouched
    W = X[301:331][None]
    assert torch.allclose(basis.project_windows(W, miss[301:331][None])[0], z[330])


def test_z_uses_only_the_last_l_days():
    X, miss, layout = toy()
    basis, z = TemporalBasis.fit(X, miss, torch.arange(300), layout, 30, 8)
    t = 200
    X2 = X.clone()
    X2[t + 1 :] = 3.0
    X2[: t - 29] = -3.0
    assert torch.allclose(basis.project(X2, miss)[t], z[t])
    X2[t - 29] += 1.0  # the oldest day of the window does count
    assert not torch.allclose(basis.project(X2, miss)[t], z[t])


def test_real_layout_matches_the_snapshot_and_masks_derived_paths():
    cols = json.loads((ROOT / "data/manifests/s0_v4.json").read_text(encoding="utf-8"))["feature_columns"]
    layout = load_layout(cols)
    assert 20 <= layout.p <= 40  # SPEC-§9-02
    at = {n: i for i, n in enumerate(layout.names)}
    ctx = [layout.names[i] for i in layout.context]
    keep = context_mask(layout, [(at["samsung"], at["nvda"]), (at["vix"], at["nvda"]), (at["nvda"], at["gold"])])
    assert keep[0, ctx.index("kospi")] == 0 and keep[0].sum() == len(ctx) - 1  # excess return over KOSPI
    assert keep[1, ctx.index("vix")] == 0
    assert keep[2].all()
