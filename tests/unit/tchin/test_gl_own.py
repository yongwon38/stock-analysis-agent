"""GL-CHIN on own returns: ended labels only, exact solver, market series kept, Bayesian corrections, gated real run.

# REQ: SPEC-§1.2-02, SPEC-§1.2-06, SPEC-§8.1-02, SPEC-§8.1-04, SPEC-§9-05
"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.tchin.gl import own as ow
from src.tchin.gl import real3, run3
from src.tchin.gl.fixed import Windows, group_lasso
from src.tchin.model.temporal_basis import GroupLayout

CPU, D, S = torch.device("cpu"), 400, 8


def toy(seed=0, cut=None):
    rng = np.random.default_rng(seed)
    x, m = rng.standard_normal((S * D, 3)), rng.standard_normal((D, 3))
    day = np.tile(np.arange(D), S)
    if cut is not None:
        x[day >= cut], m[cut:] = 7.0, -7.0
    store = SimpleNamespace(own=pd.DataFrame(x, columns=["r", "v", "p"]), day=day, stock=np.repeat(np.arange(S), D), start=np.arange(S + 1) * D,
                            symbols=[str(i) for i in range(S)], target=0)
    layout = GroupLayout(("own", "own_volume", "peers", "a", "b", "c"), np.arange(6), np.ones(6, bool), (), {})
    d = SimpleNamespace(store=store, dates=pd.bdate_range("2010-01-04", periods=D), day_x=pd.DataFrame(m, columns=list("abc")), layout=layout)
    return d, (store.stock != 0) & (day >= 5)


CFG = {"windows": [1, 3], "representative": {"own": "r", "own_volume": "v", "peers": "p"}}


def design(d, use, stop=300, end=D):
    return ow.Own.build(Windows(d, CFG), d, use | (d.store.stock == 0), use, stop, end, CPU)


def full_matrix(g, days):
    x = [(torch.cat([g.own_part(at, t[seg]), g.day_part(t)[seg]], 1).numpy(), seg, at) for at, seg, t in g.chunks(days)]
    return np.concatenate([a for a, _, _ in x]), np.concatenate([a for _, _, a in x])


def test_past_mean_uses_only_ended_labels():
    y = np.arange(300.0)[:, None]
    m = ow.past_mean(y, np.array([0, 300]), [5], least=10)[:, 0]
    assert m[14] == np.arange(10).mean() and m[13] == 0  # on day 14 the labels of days 0..9 have ended
    z = y.copy()
    z[100:] = 1e6
    assert np.array_equal(ow.past_mean(z, np.array([0, 300]), [5], 10)[:105], m[:105, None])


def test_thirty_days_are_consecutive_pieces_of_one_stock():
    r = np.random.default_rng(0).standard_normal(200)
    lab = lambda h: np.concatenate([[r[t + 1 : t + 1 + h].sum() if t + h < 100 else np.nan for t in range(100)] for r in (r[:100], r[100:])])  # noqa: E731
    got = ow.chained(np.column_stack([lab(5), lab(20)]), np.array([0, 100, 200]), [5, 20], (20, 5, 5))
    np.testing.assert_allclose(got, lab(30))


def test_moments_equal_the_plain_day_weighted_ones():
    d, use = toy()
    g = design(d, use)
    y = np.random.default_rng(1).standard_normal((len(g.row), 2))
    y[~use[g.row] | (np.random.default_rng(2).random(len(g.row)) < 0.2)] = np.nan
    days = np.arange(5, 300)
    m = ow.moments(g, y, days)
    X, at = full_matrix(g, days)
    ok = np.isfinite(y[at, 0])
    X, v, day = X[ok].astype(float), y[at][ok], d.store.day[g.row[at]][ok]
    w = 1 / np.bincount(day)[day]
    w = w / w.sum()
    X, v = X - w @ X, v - w @ v
    np.testing.assert_allclose(m["G"].numpy(), (X * w[:, None]).T @ X, atol=1e-5)
    np.testing.assert_allclose(m["b"].numpy(), (X * w[:, None]).T @ v, atol=1e-5)


def planted_fit(which):
    d, use = toy()
    g = design(d, use)
    X, at = full_matrix(g, np.arange(D))
    assert np.array_equal(at, np.arange(len(g.row)))
    c = {"market_pair": g.group.numpy().max(), "market_main": int(g.group[g.n_own])}[which]
    col = int(np.flatnonzero(g.group.numpy() == c)[0])
    y = (X[:, col] + 0.3 * np.random.default_rng(3).standard_normal(len(X)))[:, None]
    y[~use[g.row]] = np.nan
    return g, ow.moments(g, y, np.arange(5, 300)), c, y


@pytest.mark.parametrize("which", ["market_main", "market_pair"])
def test_market_series_and_their_products_are_kept_and_found(which):
    g, m, c, y = planted_fit(which)
    B, log = ow.path(m["G"], m["b"][:, 0], g.group, [0.8, 0.5])
    on = ow.norms(B[:, 0], g.group, int(g.group.max()) + 1) > 0
    assert on[c] and on.sum() <= 2
    assert log[1]["gap"] < 1e-3 * log[1]["penalty"]


def test_path_equals_the_full_solution_and_outputs_add_up():
    g, m, _, y = planted_fit("market_pair")
    B, log = ow.path(m["G"], m["b"][:, 0], g.group, [0.5, 0.3], precision=1e-8)
    whole, _ = group_lasso(m["G"], m["b"], torch.tensor([log[1]["penalty"]], dtype=torch.float64), g.group, 50000, 1e-9)
    np.testing.assert_allclose(B[:, 1].numpy(), whole[:, 0].numpy(), atol=1e-6)
    a = m["y"][0] - m["x"] @ B
    _, f = ow.outputs(g, B, a, np.arange(D))
    np.testing.assert_allclose(ow.block_outputs(g, B[:, 1], np.arange(D)).sum(1) + float(a[1]), f[:, 1], atol=1e-4)


def test_noise_weights_match_a_plain_long_run_variance_and_punish_market_blocks():
    d, use = toy()
    g = design(d, use)
    common, own = np.random.default_rng(4).standard_normal(D), np.random.default_rng(5).standard_normal(len(g.row))
    y = (common[d.store.day[g.row]] + 0.2 * own)[:, None]
    y[~use[g.row]] = np.nan
    days = np.arange(5, 300)
    m = ow.moments(g, y, days, 4)
    X, at = full_matrix(g, days)
    ok = np.isfinite(y[at, 0])
    X, v, day = X[ok].astype(float), y[at, 0][ok], d.store.day[g.row[at]][ok]
    dm = lambda q: pd.DataFrame(q).groupby(day).mean().to_numpy()  # noqa: E731
    e = dm(X * v[:, None]) - dm(X).mean(0) * dm(v) - dm(X) * dm(v).mean()
    e -= e.mean(0)
    want = (e**2).sum(0) + sum(2 * (1 - k / 5) * (e[k:] * e[:-k]).sum(0) for k in range(1, 5))
    np.testing.assert_allclose(m["noise"][:, 0].numpy(), want / len(e), rtol=1e-3, atol=1e-6)
    w, last = ow.block_weights(m["noise"][:, 0], g.group).numpy(), g.group.numpy()
    market, stock = np.unique(last[g.n_own + 6 :]), np.unique(last[6 : g.n_own])
    assert w[market].mean() > 1.5 * w[stock].mean()
    B, log = ow.path(m["G"], m["b"][:, 0], g.group, [0.5], weight=ow.block_weights(m["noise"][:, 0], g.group), precision=1e-8)
    n = ow.norms(2 * (m["b"][:, 0] - m["G"] @ B[:, 0]), g.group, len(w)).numpy()
    assert (n <= log[0]["penalty"] * w * (1 + 1e-6)).all()


def test_nothing_after_the_stop_day_changes_the_fit():
    out = []
    for cut in (None, 300):
        d, use = toy(cut=cut)
        g = design(d, use)
        y = np.random.default_rng(1).standard_normal((len(g.row), 1))
        m = ow.moments(g, np.where(use[g.row][:, None], y, np.nan), np.arange(5, 300), 4)
        out.append(m)
    for k in ("G", "b", "noise"):
        assert torch.equal(out[0][k], out[1][k])


def test_adapter_shrinks_noise_and_learns_a_repeated_pattern():
    rng = np.random.default_rng(0)
    phi, e = np.column_stack([np.ones(3000), rng.standard_normal((3000, 4))]), rng.standard_normal(3000)
    w = np.ones(3000)
    b, log = ow.adapter(phi, e + 0.3 * phi[:, 2], w)
    assert abs(b[2] - 0.3) < 0.06 and log["evidence_gain"] > 5
    small, few = ow.adapter(phi, e + 0.3 * phi[:, 2], w / 120)
    assert np.linalg.norm(small) < np.linalg.norm(b) and abs(few["n_effective"] - 25) < 1e-9
    none = [np.linalg.norm(ow.adapter(phi, rng.standard_normal(3000), w)[0]) for _ in range(20)]
    assert np.median(none) < 0.03


def test_components_are_scaled_on_the_fit_rows_only():
    c = np.random.default_rng(0).standard_normal((500, 6)) * np.arange(1, 7)
    fit = np.arange(500) < 300
    a = ow.components(c, fit, np.ones(500), 3)
    c[~fit] *= 100
    b = ow.components(c, fit, np.ones(500), 3)
    np.testing.assert_allclose(np.abs(a[fit]), np.abs(b[fit]))
    np.testing.assert_allclose(a[fit][:, 1:].std(0), 1)


def test_verdict_needs_two_horizons_and_one_sure_difference():
    r = [{"model": m, "h": h, "r2": v, "r2_first8": v, "r2_last9": v} for h in (1, 5, 20) for m, v in (("R0", 0.01), ("GSL", 0.02 if h < 20 else 0.0))]
    t = pd.DataFrame(r).set_index(["model", "h"])
    q = pd.DataFrame({"question": "use_r0", "h": [1, 5, 20], "holm_hi": [0.1, -0.1, -0.1]}).set_index(["question", "h"])
    v = real3.judge(t, q, [1, 5, 20], "GSL", "use_r0")
    assert v == {"horizons": [1, 5], "candidate": True, "significant": [5], "development_pass": True}
    t.loc[("GSL", 5), "r2_last9"] = 0.0
    assert not real3.judge(t, q, [1, 5, 20], "GSL", "use_r0")["candidate"]


def test_real_run_needs_the_planted_test_of_the_same_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(run3, "OUT", tmp_path)
    assert not run3.allowed()
    f = tmp_path / "synthetic.json"
    f.write_text(json.dumps({"verdict": {"passes": True}, "config_sha256": "other"}), encoding="utf-8")
    assert not run3.allowed()
    f.write_text(json.dumps({"verdict": {"passes": True}, "config_sha256": run3.mf.sha256_lf(run3.CONFIG)}), encoding="utf-8")
    assert run3.allowed()


def test_a_failed_planted_test_needs_the_users_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(run3, "OUT", tmp_path)
    assert not run3.allowed("go on")  # the planted test must have been run
    f = tmp_path / "synthetic.json"
    f.write_text(json.dumps({"verdict": {"passes": False}, "config_sha256": run3.mf.sha256_lf(run3.CONFIG)}), encoding="utf-8")
    assert not run3.allowed()
    assert run3.allowed("go on")
