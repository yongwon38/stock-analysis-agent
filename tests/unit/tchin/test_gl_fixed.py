"""GL-CHIN second attempt: exact group lasso, stage 2 starts at stage 1, centered forecasts, past-only, gated real run.

# REQ: SPEC-§1.2-02, SPEC-§1.2-06, SPEC-§8.1-02, SPEC-§9-05
"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.tchin.gl import fixed as fx
from src.tchin.gl import run2 as g
from src.tchin.gl.data import trailing
from src.tchin.model.temporal_basis import GroupLayout

CPU = torch.device("cpu")
D, S = 400, 8
OWN = ["r", "v", "p", "r__mask"]
C = {"windows": [1, 3], "representative": {"own": "r", "own_volume": "v", "peers": "p"}}


def toy(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((S * D, 3))
    store = SimpleNamespace(own=pd.DataFrame(np.column_stack([x, np.zeros(S * D)]), columns=OWN), day=np.tile(np.arange(D), S), stock=np.repeat(np.arange(S), D),
                            start=np.arange(S + 1) * D, symbols=[str(i) for i in range(S)], target=0)
    layout = GroupLayout(("own", "own_volume", "peers", "m1", "m2"), np.array([0, 1, 2, 0, 3, 4]), np.array([True, True, True, False, True, True]), (), {})
    d = SimpleNamespace(store=store, dates=pd.bdate_range("2010-01-04", periods=D), day_x=pd.DataFrame(rng.standard_normal((D, 2)), columns=["a", "b"]), layout=layout)
    d.use = (store.stock != 0) & (store.day >= 29)
    return d


def design(d, stop=300, end=D):
    return fx.Design.build(fx.Windows(d, C), d, d.use, stop, end, CPU)


def label(d, noise=0.5):
    o = trailing(d.store.own[["r"]].to_numpy(float), d.store.start, [3])[:, 0]
    m = trailing(d.day_x[["b"]].to_numpy(float), np.array([0, D]), [1])[:, 0][d.store.day]
    return o * m * 3 + noise * np.random.default_rng(5).standard_normal(len(o))


def solved(d, y, lam=0.3):
    q = design(d)
    m = fx.moments(q, y[q.row][:, None], np.arange(29, 300))
    B, gap = fx.group_lasso(m["G"], m["b"], torch.tensor([lam], dtype=torch.float64), q.group, 20000, 1e-8)
    return q, m, B, gap


def test_moments_equal_a_plain_day_weighted_regression():
    d = toy()
    y = label(d)
    q, m, B, _ = solved(d, y, 0.0)
    rows, target, w = [], [], []
    for t in range(29, 300):
        at, seg = q.days(np.array([t]))
        x = q.matrix(at, seg, np.array([t])).numpy()
        v = y[q.row[at]]
        rows.append(x), target.append(v - v.mean()), w.append(np.full(len(v), len(v) ** -0.5))
    x, v, w = np.concatenate(rows), np.concatenate(target), np.concatenate(w)
    np.testing.assert_allclose(m["G"].numpy(), (x * w[:, None]).T @ (x * w[:, None]) / 271, atol=1e-5)
    ols = np.linalg.lstsq(x * w[:, None], v * w, rcond=None)[0]
    np.testing.assert_allclose(B[:, 0].numpy(), ols, atol=2e-3)


def test_group_lasso_is_optimal_and_finds_only_the_planted_pair():
    d = toy()
    q, m, B, gap = solved(d, label(d))
    assert gap < 1e-8
    grad = 2 * (m["b"] - m["G"] @ B)[:, 0]
    n = int(q.group.max()) + 1
    on = torch.zeros(n, dtype=torch.float64).index_add(0, q.group, B[:, 0] ** 2) > 0
    size, norm = torch.bincount(q.group), torch.zeros(n, dtype=torch.float64).index_add(0, q.group, grad**2).sqrt()
    limit = 0.3 * (size / fx.BLOCK) ** 0.5
    assert (norm[~on] <= limit[~on] + 1e-7).all() and torch.allclose(norm[on], limit[on].double(), atol=1e-6)
    pair = [tuple(p) for p in q.pairs].index((0, 4))
    assert on[3 + pair] and B[3 * 2 + pair * 4 :][:4].abs().argmax() == 2  # own window 3 (second) with market window 1 (first)


def net_of(d, lam=0.1):
    y = label(d)
    q, _, B, _ = solved(d, y, lam)
    z = fx.Paths.build(q, d, 300, 20, 4, 5, CPU)
    number = torch.tensor([0, 1, 2, -1])[z.feature]
    return q, B, fx.Learned(q, z, B[:, 0], number), y


def test_stage_2_starts_at_stage_1_and_forecasts_have_day_mean_zero():
    q, B, net, y = net_of(toy())
    days = np.arange(300, D)
    f = fx.forecast(net, days)
    np.testing.assert_allclose(f, fx.predict(q, B, days)[:, 0], atol=1e-5)
    at, seg = q.days(days)
    assert np.abs(np.bincount(seg.numpy(), f)).max() < 1e-4
    before = [p.clone() for p in (net.Wo, net.Wd, net.C)]
    c = {"lr_coefficient": 1e-2, "lr_projection": 1e-2, "ridge_projection": 0.0, "days_per_batch": 16, "max_epochs": 3, "checks_per_epoch": 2, "patience": 9}
    steps, curve = fx.learn(net, y[q.row], np.arange(29, 250), np.arange(250, 300), c, 0)
    if steps == 0:  # no check was better than stage 1, which is then kept exactly
        assert min(curve) == curve[0] and all(torch.equal(a, b) for a, b in zip(before, (net.Wo, net.Wd, net.C), strict=True))
    fx.learn(net, y[q.row], np.arange(29, 250), None, c, 0, 5)
    assert all(not torch.equal(a, b) for a, b in zip(before, (net.Wo, net.Wd, net.C), strict=True))


def test_paths_are_the_t_chin_paths():
    d = toy()
    q = design(d)
    z = fx.Paths.build(q, d, 300, 20, 4, 5, CPU)
    assert torch.isfinite(z.own).all() and z.own.shape[0] == len(q.row)
    past = torch.as_tensor(d.store.day[q.row] < 300)
    assert z.own[past].mean(0).abs().max() < 1e-3
    d2 = toy()
    d2.store.own.loc[d2.store.day >= 350, "r"] = 50.0
    z2 = fx.Paths.build(design(d2), d2, 300, 20, 4, 5, CPU)
    early = torch.as_tensor(d.store.day[q.row] < 350)
    torch.testing.assert_close(z.own[early], z2.own[early])


def world(d):
    """Enough of ``window`` to run both stages on the toy data."""
    c = {"windows": [1, 3], "representative": C["representative"], "seed": 0, "stage1": {"penalties": [0.3, 0.05], "iterations": 5000, "tolerance": 1e-7},
         "stage2": {"q": 4, "d_b": 5, "lr_coefficient": 1e-3, "lr_projection": 1e-3, "ridge_projection": 0.01, "days_per_batch": 16, "max_epochs": 2, "checks_per_epoch": 2, "patience": 3}}
    return c, {"window": {"first_test": 320, "step": 40, "search": 60}, "inputs": {"lookback": 20}}


def forecasts(d, y, monkeypatch):
    monkeypatch.setattr(g.g1, "members", lambda d, base: d.use)
    c, base = world(d)
    return g.window(d, fx.Windows(d, c), y[:, None], 5, 0, c, base, CPU)


def test_window_uses_neither_later_labels_nor_later_prices_nor_the_excluded_stock(monkeypatch):
    d = toy()
    y = label(d)
    a, log = forecasts(d, y, monkeypatch)
    assert np.isfinite(a["chin"][d.use & (d.store.day >= 320) & (d.store.day < 360)]).all() and log[0]["fixed"]["blocks"] > 0
    y2 = y.copy()
    y2[(d.store.day + 5 >= 320) | (d.store.stock == 0)] = 1e3
    b, _ = forecasts(d, y2, monkeypatch)
    d3 = toy()
    d3.store.own.loc[d3.store.day >= 340, "r"] = 9.0
    e, _ = forecasts(d3, y, monkeypatch)
    early = d.store.day < 340
    for m in a:
        np.testing.assert_array_equal(a[m], b[m])
        np.testing.assert_allclose(a[m][early], e[m][early], atol=1e-6)


def test_a_label_without_signal_may_be_forecast_as_zero(monkeypatch):
    d = toy()
    a, log = forecasts(d, np.random.default_rng(3).standard_normal(S * D), monkeypatch)
    if log[0]["fixed"]["penalty"] is None:
        assert np.nanmax(np.abs(a["chin"])) == 0


def test_gates_and_the_refusal_of_the_real_run(tmp_path, monkeypatch):
    c, base = g.read_config()
    assert c["gates"] == {"pair": 0.5, "quiet": 0.0005, "pair_unlisted": 0.25} and 99 not in c["synthetic"]["draws"] and base["snapshot"] == "s0_v4"
    row = lambda s, miss, f2: {"model": "chin", "signal": s, "miss": miss, "s2": 0.0 if s == "none" else 1.0, "f2": f2, "y2": 100.0}  # noqa: E731
    good = [row("pair", 0.4, 1), row("pair_unlisted", 0.7, 1), row("none", 0.01, 0.01)]
    assert g.judge(pd.DataFrame(good), c["gates"])[1]["passes"]
    for i, bad in enumerate((row("pair", 0.6, 1), row("pair_unlisted", 0.8, 1), row("none", 0.1, 0.1))):
        assert not g.judge(pd.DataFrame([bad if j == i else r for j, r in enumerate(good)]), c["gates"])[1]["passes"]
    monkeypatch.setattr(g, "OUT", tmp_path)
    monkeypatch.setattr(g, "load", lambda cfg: pytest.fail("data must not be read"))
    assert g.main([]) == 1
    for v in ({"passes": False}, {"passes": True}):
        (tmp_path / "synthetic.json").write_text(json.dumps({"verdict": v, "config_sha256": "old" if v["passes"] else g.mf.sha256_lf(g.CONFIG)}), encoding="utf-8")
        assert g.main([]) == 1


def test_a_stock_that_is_only_forecast_changes_nothing_else(monkeypatch):
    d = toy()
    y = label(d)
    y[d.store.stock == 0] = np.nan
    a, _ = forecasts(d, y, monkeypatch)
    c, base = world(d)
    extra = (d.store.stock == 0) & (d.store.day >= 29)
    b, _ = g.window(d, fx.Windows(d, c), y[:, None], 5, 0, c, base, CPU, extra)
    test = (d.store.day >= 320) & (d.store.day < 360)
    for m in a:
        np.testing.assert_allclose(a[m][d.use & test], b[m][d.use & test], atol=1e-5)
        assert np.isfinite(b[m][extra & test]).all()
    truth = label(d, 0.0)[extra & test]
    assert np.corrcoef(b["chin"][extra & test][:, 0], truth)[0, 1] > 0.9
