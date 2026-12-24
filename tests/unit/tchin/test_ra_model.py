"""RA-TCHIN: axial block, CHIN core, shrinkage, basis, point-in-time rules (RA-SPEC §9 test list)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.tchin.ra import basis, run
from src.tchin.ra.axial import AxialBlock, GroupTokenizer, SharedAxialEncoder, UntiedAxialEncoder
from src.tchin.ra.chin import ModelConfig, RATchin
from src.tchin.ra.features import StageData, anchor
from src.tchin.ra.linear import crossfit_residual, screen_pairs
from src.tchin.ra.shrinkage import fit_joint, fit_shrinkage, fit_staged
from src.tchin.ra.training import Ensemble, TrainConfig, fit

B, T, P, D = 3, 6, 5, 8


@pytest.fixture
def xv():
    torch.manual_seed(0)
    valid = torch.rand(B, T, P) > 0.3
    return torch.randn(B, T, P, D), valid


@pytest.mark.parametrize("axes", ["T", "V", "TV"])
def test_block_shape_dtype_and_masked_output(xv, axes):
    x, valid = xv
    out = AxialBlock(D, 2, 0.0, axes=axes).eval()(x, valid)
    assert out.shape == x.shape and out.dtype == x.dtype
    assert (out[~valid] == 0).all() and torch.isfinite(out).all()


def test_batch_permutation_equivariance(xv):
    x, valid = xv
    f = AxialBlock(D, 2, 0.0).eval()
    perm = torch.tensor([2, 0, 1])
    torch.testing.assert_close(f(x[perm], valid[perm]), f(x, valid)[perm])


def test_invalid_tokens_never_matter(xv):
    x, valid = xv
    f = SharedAxialEncoder(AxialBlock(D, 2, 0.0), 2, 0.1).eval()
    noisy = torch.where(valid.unsqueeze(-1), x, x + 1e3 * torch.randn_like(x))
    torch.testing.assert_close(f(noisy, valid), f(x, valid))


def test_all_missing_forward_and_backward_are_finite(xv):
    x, valid = xv
    valid = valid.clone()
    valid[0] = False
    f = AxialBlock(D, 2, 0.1)
    x = x.requires_grad_(True)
    out = f(x, valid)
    out.square().sum().backward()
    assert (out[0] == 0).all() and torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in f.parameters() if p.grad is not None)


def test_k1_is_one_block_and_weights_are_shared(xv):
    x, valid = xv
    block = AxialBlock(D, 2, 0.0).eval()
    torch.testing.assert_close(SharedAxialEncoder(block, 1)(x, valid), block(x, valid))
    tied = SharedAxialEncoder(block, 3)
    untied = UntiedAxialEncoder([AxialBlock(D, 2, 0.0) for _ in range(3)])
    assert {id(p) for p in tied.parameters()} == {id(p) for p in block.parameters()}
    assert sum(p.numel() for p in untied.parameters()) == 3 * sum(p.numel() for p in tied.parameters())
    torch.testing.assert_close(tied(x, valid), block(block(block(x, valid), valid), valid))


def test_encoder_rejects_bad_steps():
    for steps, gamma in ((0, 0.0), (1, 1.0)):
        with pytest.raises(ValueError):
            SharedAxialEncoder(AxialBlock(D), steps, gamma)


def model(**kw):
    cfg = ModelConfig(p=P, n_z=4, n_market=3, slots=2, d=D, heads=2, dropout=0.0, patches=((5, T),), **kw)
    torch.manual_seed(1)
    net = RATchin(cfg, torch.tensor([[0, 1], [1, 2], [3, 4]]), torch.tensor([[0, 1, 2]]) if kw.get("n_out") else None)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.1 * torch.randn_like(p))
    args = (torch.randn(B, 4), torch.randn(B, P, 4), torch.randn(B, 3), (torch.randn(B, T, P, 10),),
            torch.rand(B, T, P) > 0.2)
    return net.eval(), args


@pytest.mark.parametrize("kw", [{}, {"gate": "static"}, {"gate": "context", "encoder": "TV"},
                                {"gate": "context", "encoder": "TV", "n_out": 5}])
def test_ledger_terms_add_up_to_the_forecast(kw):
    net, args = model(**kw)
    lin, f = net(*args)
    t = net.terms(*args)
    total = t["b"] + t["main"].sum(-1) + t["pair"].sum(-1) + (t["triple"].sum(-1) if "triple" in t else 0)
    torch.testing.assert_close(total, f)
    torch.testing.assert_close(t["linear"].sum(-1), lin)
    assert t["gate"].abs().max() <= 1


def test_contextual_gate_reads_the_tokens_and_the_static_one_does_not():
    for kw, changes in (({"gate": "context", "encoder": "TV"}, True), ({"gate": "static"}, False)):
        net, args = model(**kw)
        other = (*args[:3], (args[3][0] + 1.0,), args[4])
        assert (not torch.equal(net(*args)[1], net(*other)[1])) is changes


def test_contextual_gate_needs_an_encoder():
    with pytest.raises(ValueError):
        ModelConfig(p=P, n_z=1, n_market=1, gate="context")


def test_tokenizer_adds_group_and_time_embeddings():
    f = GroupTokenizer(2, P, D, ((5, 3), (1, 5)))
    out = f((torch.zeros(B, 3, P, 10), torch.zeros(B, 5, P, 2)))
    assert out.shape == (B, 8, P, D)
    torch.testing.assert_close(out[0, 7, 2], f.phi[1].bias + f.group[2] + f.time[7])


# ---------------------------------------------------------------- shrinkage


def test_shrinkage_formula_and_zero_correction():
    e, d = np.array([1.0, -1.0, 2.0]), np.array([2.0, -2.0, 4.0])
    assert fit_shrinkage(e, d) == pytest.approx(0.5)
    assert fit_shrinkage(e, d, eta=24.0) == pytest.approx(0.25)
    assert fit_shrinkage(e, -d) == 0.0 and fit_shrinkage(e, np.zeros(3)) == 0.0


def test_joint_ridge_matches_a_grid_and_does_not_double_count():
    rng = np.random.default_rng(0)
    for _ in range(20):
        e, a, c = rng.normal(size=(3, 40))
        c = c + rng.normal() * a
        eta = rng.uniform(0, 20, 2)
        g = np.linspace(0, 1, 101)
        x, y = np.meshgrid(g, g)
        risk = ((e[:, None, None] - x * a[:, None, None] - y * c[:, None, None]) ** 2).sum(0) + eta[0] * x**2 + eta[1] * y**2
        lam = fit_joint(e, a, c, *eta)
        got = ((e - lam[0] * a - lam[1] * c) ** 2).sum() + eta[0] * lam[0] ** 2 + eta[1] * lam[1] ** 2
        assert got <= risk.min() + 1e-9
    e = rng.normal(size=50)
    assert sum(fit_joint(e, e, e, 1e-6, 1e-6)) == pytest.approx(1.0, abs=1e-3)  # the same signal counted once
    assert sum(fit_staged(e, e, e)) == pytest.approx(1.0)


# ---------------------------------------------------------------- basis


def test_basis_holds_exact_recent_sums_and_ignores_missing_days():
    rng = np.random.default_rng(0)
    x, seen = rng.normal(size=(200, 2)), rng.random((200, 2)) > 0.1
    u = basis.project(x, seen, basis.box_basis(120, 4))
    assert np.isnan(u[:119]).all() and np.isfinite(u[119:]).all()
    t = 150
    for k, w in enumerate((1, 5, 20, 120)):
        s, n = np.where(seen, x, 0)[t - w + 1:t + 1].sum(0), seen[t - w + 1:t + 1].sum(0)
        np.testing.assert_allclose(u[t, :, k] * n, s, atol=1e-6)
    general = basis.project(x, seen, basis.box_basis(120, 4) * 0.5)  # the non-cumulative path
    np.testing.assert_allclose(general[119:], u[119:], atol=1e-6)


# ---------------------------------------------------------------- point in time


def test_anchor_uses_only_matured_labels():
    y = np.arange(50, dtype=float)
    m = anchor(y, h=5, min_labels=3)
    assert np.isnan(m[:7]).all() and m[7] == pytest.approx(np.mean([0, 1, 2]))
    changed = y.copy()
    changed[26:] = 1e6
    np.testing.assert_array_equal(anchor(changed, 5, 3)[:31], m[:31])


def cfg_small():
    return {"lookback": 120, "min_anchor_labels": 50}


def test_segment_and_validation_purge_unfinished_labels():
    y = np.random.default_rng(0).normal(size=900)
    t = run.Task("h20", 20, y)
    seg = run.segment([t], 600, cfg_small())
    assert seg.rows[0].max() + 20 < 600 and seg.rows[0].min() >= 119
    vr, _ = run.validation([t], seg, 700)
    assert vr[0].min() == 600 and vr[0].max() + 20 < 700
    y2 = y.copy()
    y2[580:] = 99.0  # every label that ends on or after day 600
    again = run.segment([run.Task("h20", 20, y2)], 600, cfg_small())
    assert again.level == seg.level and again.s == seg.s
    np.testing.assert_array_equal(again.target[0, seg.rows[0]], seg.target[0, seg.rows[0]])


def raw_rows(n_folds=3, h=20):
    rng = np.random.default_rng(1)
    parts = []
    for k in range(n_folds):
        for name, a in (("cal", 100 * k), ("test", 100 * (k + 1))):
            c = rng.normal(size=100)
            parts.append(pd.DataFrame({"task": "x", "h": h, "fold": k, "segment": name, "pos": np.arange(a, a + 100),
                                       "y": 0.5 * c + rng.normal(size=100), "m": 0.0, "linear": 0.0, "chin": c}))
    return pd.concat(parts, ignore_index=True), {k: 100 * (k + 1) for k in range(n_folds)}


def test_lambda_ignores_the_test_window_and_unfinished_labels():
    raw, starts = raw_rows()
    base = run.calibrate(raw, starts)
    changed = raw.copy()
    late = (changed["segment"] == "test") | (changed["pos"] + 20 >= starts[1])
    changed.loc[late, "y"] = 1e3
    again = run.calibrate(changed, starts)
    for k in (0, 1):
        assert again.loc[again["fold"] == k, "lam_c"].iloc[0] == base.loc[base["fold"] == k, "lam_c"].iloc[0]
    assert base["lam_c"].between(0, 1).all() and (base["lam_l"] == 0).all()


def test_crossfit_and_screening_use_training_rows_only():
    rng = np.random.default_rng(0)
    z, u = rng.normal(size=(800, 3)), rng.normal(size=(800, 5, 2))
    y = z[:, 0] + 2 * u[:, 1, 0] * u[:, 3, 1] + 0.1 * rng.normal(size=800)
    rows, lin = np.arange(0, 600), {"kind": "ridge", "alpha": 0.01}
    r = crossfit_residual(z, y, rows, 5, lin)
    assert np.isnan(r[:120]).all() and np.isnan(r[600:]).all()
    y2 = y.copy()
    y2[355:] = 1e4  # labels of the 4th block on, and those that end inside it
    np.testing.assert_array_equal(crossfit_residual(z, y2, rows, 5, lin)[:355], r[:355])
    assert screen_pairs(u, r, rows, 1).tolist() == [[1, 3]]


# ---------------------------------------------------------------- training


def toy(n=400):
    rng = np.random.default_rng(0)
    f = lambda *s: torch.as_tensor(rng.normal(size=s), dtype=torch.float32)  # noqa: E731
    return StageData(f(n, 4), {4: f(n, P, 4)}, f(n, 3), {5: f(n, P, 10)}, {5: torch.ones(n, P, dtype=bool)},
                     list("abcd"), np.ones(n))


def small(**kw):
    return ModelConfig(p=P, n_z=4, n_market=3, slots=2, d=D, heads=1, dropout=0.0, patches=((5, T),), **kw)


def test_side_by_side_training_equals_separate_training():
    data = toy()
    rng = np.random.default_rng(1)
    target = rng.normal(size=(2, 400, 1))
    rows = [np.arange(50, 300), np.arange(50, 250)]
    pairs = np.stack([[[0, 1], [2, 3]], [[1, 4], [0, 2]]])
    tc, steps = TrainConfig(lr=1e-2, batch=16), np.array([7, 4])
    kw = {"gate": "context", "encoder": "TV"}
    both, _ = fit(small(**kw), tc, data, target, rows, pairs, steps=steps, device="cpu")
    f_both = both.predict(data, np.arange(300, 400))[1]
    for i in range(2):
        one, _ = fit(small(**kw), tc, data, target[i:i + 1], rows[i:i + 1], pairs[i:i + 1], steps=steps[i:i + 1],
                     device="cpu")
        np.testing.assert_allclose(one.predict(data, np.arange(300, 400))[1][0], f_both[i], atol=1e-4)


def test_training_finds_a_pair_and_step_zero_means_no_correction():
    data = toy(1200)
    u = data.u[4].numpy()
    y = (u[:, 0, 1] * u[:, 1, 2])[None, :, None]
    rows, val = [np.arange(0, 900)], [np.arange(900, 1200)]
    tc = TrainConfig(lr=1e-2, rho2=0.0, rho_e=0.0, max_steps=600)
    _, info = fit(small(), tc, data, y, rows, np.array([[[0, 1]]]), val, y, device="cpu")
    assert info["val_mse"][0] < 0.5 * np.mean(y[0, 900:] ** 2)
    _, info = fit(small(), tc, data, y, rows, np.array([[[0, 1]]]), val, -y, device="cpu")
    assert info["best_step"][0] == 0


def test_batch_reads_no_day_after_the_origin():
    data = toy()
    net = Ensemble(small(gate="context", encoder="TV"), np.array([[[0, 1]]]), None, 0, "cpu")
    before = net.predict(data, np.arange(200, 210))[1]
    for x in (data.z, data.u[4], data.market, data.tokens[5]):
        x[210:] = 1e6
    np.testing.assert_array_equal(net.predict(data, np.arange(200, 210))[1], before)


def test_no_teacher_in_the_package():
    # REQ: RA-SPEC-§12 (no teacher, pseudo-label or distillation loss)
    code = "\n".join(p.read_text(encoding="utf-8").lower() for p in Path("src/tchin/ra").glob("*.py"))
    for word in ("lightgbm", "lgbm", "xgb", "distill", "pseudo-label", "pseudo_label"):
        assert word not in code


def test_group_penalties_give_exact_zeros_and_keep_the_signal():
    # REQ: RA-SPEC-§8.1 (rho_E on pairs; rho_M on the main effects by the approved change)
    data = toy(1200)
    u = data.u[4].numpy()
    noise = np.random.default_rng(2).normal(size=1200)
    y = (u[:, 0, 1] * u[:, 1, 2] + u[:, 2, 0] + noise)[None, :, None]
    pairs = np.array([[[0, 1], [1, 2], [3, 4], [0, 4]]])
    tc = TrainConfig(lr=1e-2, rho2=1e-4, rho_e=0.15, rho_m=0.4)
    ens, _ = fit(small(gate="static"), tc, data, y, [np.arange(1200)], pairs, steps=np.array([1500]), device="cpu")
    w = ens.params["w"][0, 0].norm(dim=-1)
    a = ens.params["main_lin"][0, 0].norm(dim=-1) + ens.params["main_out"][0, 0].norm(dim=-1)  # either part
    assert w[0] > 0.1 and (w[1:] == 0).all()
    assert a[2] > 0.5 and (a[[0, 1, 3, 4]] == 0).all()


def test_group_penalty_reaches_the_minimum_also_when_gradients_are_clipped():
    data = toy(400)
    u = data.u[4].numpy().astype(float)
    y = 3 * u[:, 2, 0]
    tc = TrainConfig(lr=1e-2, batch=400, rho2=0.0, rho_e=1.0, rho_m=1.0, clip=0.1)
    ens, _ = fit(small(gate="static"), tc, data, y[None, :, None], [np.arange(400)], np.array([[[0, 1]]]),
                 steps=np.array([3000]), device="cpu", warm=None)
    ens.params = {k: v.detach() for k, v in ens.params.items()}
    lin, f = (x[0, :, 0] for x in ens.predict(data, np.arange(400)))
    # one-dimensional check: slope of the shrunken fit is close to 3 - rho / (2 E[u^2])
    slope = np.polyfit(u[:, 2, 0], lin + f, 1)[0]
    assert slope == pytest.approx(3 - 0.5 / np.mean(u[:, 2, 0] ** 2), abs=0.35)


def test_l2_penalty_solves_the_written_objective():
    # REQ: RA-SPEC-§8.1: the linear branch alone is a ridge regression, min mean(r^2) + rho_L ||beta||^2
    data = toy(400)
    z = data.z.numpy().astype(float)
    y = z @ np.array([1.0, -0.5, 0.0, 0.2])
    cfg = ModelConfig(p=P, n_z=4, n_market=3, chin=False)
    tc = TrainConfig(lr=1e-2, batch=400, rho_l=0.5)
    ens, _ = fit(cfg, tc, data, y[None, :, None], [np.arange(400)], np.array([[[0, 1]]]), steps=np.array([1500]),
                 device="cpu")
    want = np.linalg.solve(z.T @ z / 400 + 0.5 * np.eye(4), z.T @ y / 400)
    np.testing.assert_allclose(ens.params["beta"][0, 0].numpy(), want, atol=1e-3)


def test_warm_start_reproduces_the_lasso_and_reads_training_rows_only():
    from src.tchin.ra.warmstart import start

    data = toy(1500)
    u = data.u[4]
    noise = torch.as_tensor(np.random.default_rng(3).normal(size=1500), dtype=torch.float32)
    truth = 0.3 * u[:, 0, 1] * u[:, 1, 2] + 0.3 * u[:, 2, 0] * u[:, 2, 3]
    y = (truth + noise)[None, :, None]
    pairs = np.array([[[0, 1], [1, 2], [3, 4]]])

    def forecast(y):
        ens = Ensemble(small(gate="static"), pairs, None, 0, "cpu")
        start(ens.params, data.z, u, y, [np.arange(1000)], ens.buffers["pairs"], [5])
        return sum(ens.predict(data, np.arange(1000, 1500)))[0, :, 0]

    f = forecast(y)
    s = truth[1000:].numpy()
    assert 1 - ((s - f) ** 2).sum() / (s ** 2).sum() > 0.7
    y2 = y.clone()
    y2[:, 1000:] = 1e6
    np.testing.assert_array_equal(forecast(y2), f)
