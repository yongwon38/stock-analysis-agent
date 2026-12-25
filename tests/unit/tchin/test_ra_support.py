"""RA-TCHIN: inputs, ledger, sensitivity, distribution, serving, synthetic targets, evaluation rules."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.tchin.ra import evaluate, ledger, scale, serving
from src.tchin.ra.chin import ModelConfig
from src.tchin.ra.features import TARGET, TOKENS, Inputs, StageData
from src.tchin.ra.synthetic import SIGNALS, make_tasks, recovery
from src.tchin.ra.training import Ensemble
from src.tchin.train.walk_forward import PLockViolation

P, D = 5, 8


def ensemble(**kw):
    rng = np.random.default_rng(0)
    f = lambda *s: torch.as_tensor(rng.normal(size=s), dtype=torch.float32)  # noqa: E731
    data = StageData(f(200, 4), {4: f(200, P, 4)}, f(200, 4), {5: f(200, P, 10)}, {5: torch.ones(200, P, dtype=bool)},
                     list("abcd"), np.ones(200))
    cfg = ModelConfig(p=P, n_z=4, n_market=4, slots=2, d=D, heads=2, dropout=0.1, patches=((5, 6),), gate="context",
                      encoder="TV", **kw)
    pairs = np.array([[[0, 1], [2, 3]], [[1, 4], [0, 2]]])
    ens = Ensemble(cfg, pairs, np.array([[[0, 1, 2]]] * 2), 0, "cpu")
    ens.params = {k: v + 0.1 * torch.randn_like(v) for k, v in ens.params.items()}
    return ens, data


def test_ledger_reproduces_the_calibrated_forecast():
    ens, data = ensemble()
    rows, names = np.arange(100, 110), list("vwxyz")
    lin, f = ens.predict(data, rows)
    led = ledger.ledger(ens, 1, data, rows, names, m=0.01, s=0.05, lam_l=0.4, lam_c=0.7)
    mu = pd.Series(0.01 + 0.05 * (0.4 * lin[1, :, 0] + 0.7 * f[1, :, 0]), index=rows)
    assert ledger.check_sum(led, mu) < 1e-7
    assert set(led["kind"]) == {"anchor", "linear", "chin_level", "main", "pair", "triple"}
    assert led.loc[led["kind"] == "pair", "gate"].notna().all()
    with pytest.raises(ValueError):
        ledger.check_sum(led[led["kind"] != "pair"], mu)
    lag = ledger.lag_ledger(ens, 1, data, rows, names)
    assert len(lag) == 10 * P * 4


def test_masking_sensitivity_reruns_the_forward_pass_and_leaves_the_data_alone():
    ens, data = ensemble()
    before = data.u[4].clone()
    t = ledger.masking_sensitivity(ens, data, np.arange(100, 120), list("vwxyz"), {"v": [0, 1], "_context": [2, 3]})
    assert (t[["member0", "member1"]] > 0).all().all()
    torch.testing.assert_close(before, data.u[4])


def test_attention_maps_are_averages_over_valid_queries():
    ens, data = ensemble()
    maps = ledger.attention_maps(ens, 0, data, np.arange(100, 110))
    assert maps["time"].shape == (6, 6) and maps["variable"].shape == (P, P)
    np.testing.assert_allclose(maps["variable"].sum(1), 1, atol=1e-5)


# ---------------------------------------------------------------- distribution


def test_t_scale_is_not_a_standard_deviation():
    assert scale.t_scale_from_sd(np.array([1.0]), 4.0)[0] == pytest.approx(np.sqrt(0.5))
    assert scale.sd_from_t_scale(scale.t_scale_from_sd(np.array([0.3]), 5.0), 5.0)[0] == pytest.approx(0.3)
    with pytest.raises(ValueError):
        scale.t_scale_from_sd(np.array([1.0]), 2.0)


def test_scale_head_keeps_the_frozen_mean_and_finds_the_spread():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 2))
    r = np.exp(0.5 * x[:, 0]) * rng.standard_t(6, 3000)
    fitted = scale.fit_scale(x[:2000], r[:2000], x[2000:], r[2000:])
    loc, sig, nu = fitted(x[2000:], np.full(1000, 0.02), 0.1)
    assert (loc == 0.02).all() and (sig > 0).all() and (nu > 2).all()
    assert np.corrcoef(np.log(sig), x[2000:, 0])[0, 1] > 0.9
    q = scale.check_distribution(0.02 + 0.1 * r[2000:], loc, sig, nu)
    assert abs(q["pit_mean"] - 0.5) < 0.05 and abs(q["var_breach_0.05"] - 0.05) < 0.03


def test_joint_fit_is_rejected_when_the_mean_gets_worse():
    y = np.array([1.0, -1.0])
    assert scale.accept_joint(y, np.zeros(2), np.array([0.5, -0.5]))
    assert not scale.accept_joint(y, np.zeros(2), np.array([-0.5, 0.5]))


# ---------------------------------------------------------------- serving


def test_as_of_drops_later_and_unknown_publications():
    o = pd.DataFrame({"column": ["a", "a", "a", "b"], "event_time": ["2024-01-02", "2024-01-03", "2024-01-03", "2024-01-03"],
                      "available_at": ["2024-01-02 18:00+09:00", "2024-01-03 18:00+09:00", "2024-01-04 18:00+09:00", None],
                      "value": [1.0, 2.0, 3.0, 9.0]})
    got = serving.as_of(o, pd.Timestamp("2024-01-03 18:00", tz="Asia/Seoul"))
    assert got["column"].tolist() == ["a"] and got["value"].tolist() == [2.0]
    with pytest.raises(ValueError):
        serving.as_of(o, pd.Timestamp("2024-01-03 18:00"))


def test_fallback_registry_and_drift(tmp_path):
    assert serving.with_fallback(0.02, 0.01, 1.0) == (0.02, "model")
    assert serving.with_fallback(float("nan"), 0.01, 1.0)[0] == 0.01
    assert serving.with_fallback(0.02, 0.01, 0.5)[1].startswith("fallback")
    reg = serving.Registry(tmp_path)
    reg.add("m1", b"abc", "c", "s", "2024-01-01")
    assert reg.load("m1") == b"abc"
    with pytest.raises(ValueError):
        reg.add("m1", b"x", "c", "s", "2024-01-01")
    (tmp_path / "m1.bin").write_bytes(b"changed")
    with pytest.raises(ValueError):
        reg.load("m1")
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"same": rng.normal(size=2000), "moved": rng.normal(size=2000)})
    new = pd.DataFrame({"same": rng.normal(size=500), "moved": rng.normal(2, 1, 500)})
    assert serving.drift(ref, new)["drift"].to_dict() == {"moved": True, "same": False}
    assert serving.pending_record({"y_true": 0.1})["y_true"] is None


# ---------------------------------------------------------------- real inputs (skipped without the snapshot)


@pytest.fixture(scope="module")
def real():
    from src.tchin.ra import run

    cfg = run.load_config()
    try:
        ctx = run.context(cfg)
    except FileNotFoundError:
        pytest.skip("snapshot s0_v4 is not on this machine")
    return cfg, ctx, Inputs(ctx.frame, ctx.feature_columns, 120, "cpu")


def test_all_33_groups_and_223_columns_are_used(real):
    _, ctx, inp = real
    assert inp.p == 33 and (inp.slots >= 0).sum() == len(ctx.feature_columns) == 223
    assert sum(d * n for d, n in TOKENS["patch5"]) == sum(d * n for d, n in TOKENS["recent"]) == 120


def test_inputs_ignore_everything_after_the_origin(real):
    _, ctx, inp = real
    t = 3000
    changed = ctx.frame.copy()
    values = [c for c in ctx.feature_columns if not c.endswith("__mask")]
    changed.loc[t + 1:, values] = 7.7
    a, b = inp.stage(2500, token_days=(5, 1)), Inputs(changed, ctx.feature_columns, 120, "cpu").stage(2500, token_days=(5, 1))
    for x, y in zip(a.batch(torch.tensor([t]), 4, TOKENS["recent"]), b.batch(torch.tensor([t]), 4, TOKENS["recent"]), strict=True):
        for i, j in zip(x if isinstance(x, tuple) else (x,), y if isinstance(y, tuple) else (y,), strict=True):
            torch.testing.assert_close(i, j)


def test_a_missing_return_is_not_a_zero_return(real):
    _, ctx, inp = real
    gone = np.flatnonzero(ctx.frame[TARGET + "__mask"].to_numpy(float) > 0)
    assert len(gone) and np.isnan(inp.raw_z["ret_lag0"].to_numpy()[gone]).all()


def test_the_locked_period_is_refused(real):
    from src.tchin.train.walk_forward import assert_pre_p

    _, ctx, _ = real
    assert ctx.dates.max() < pd.Timestamp("2024-12-19")
    with pytest.raises(PLockViolation):
        assert_pre_p(pd.DatetimeIndex(["2024-12-19"]), ctx.cfg)


def test_planted_targets_have_the_stated_strength(real):
    cfg, _, inp = real
    tasks, truth = make_tasks(inp, cfg)
    assert len(tasks) == 1 + 3 * len(SIGNALS)
    for t in tasks[1:]:
        rho = float(t.key.split("|")[1])
        s = truth[t.key][119:]
        assert np.nanvar(s) == pytest.approx(rho, rel=1e-6) and abs(np.nanmean(s)) < 1e-9
        assert np.nanvar(t.y[119:]) == pytest.approx(1, abs=0.1)


def test_recovery_is_one_for_the_oracle_and_zero_for_the_mean():
    truth = {"linear5|0.03": np.sqrt(0.03) * np.random.default_rng(0).normal(size=100)}
    base = pd.DataFrame({"task": "linear5|0.03", "pos": np.arange(100), "fold": np.repeat([0, 1], 50), "m": 0.0,
                         "y": truth["linear5|0.03"] + np.random.default_rng(1).normal(size=100), "lam_l": 1.0, "lam_c": 1.0})
    for mu, want in ((truth["linear5|0.03"], 1.0), (0.0, 0.0)):
        got = recovery(base.assign(mu=mu, mu_raw=mu), truth).iloc[0]
        assert got["recovery_cal"] == pytest.approx(want) and got["fold_median"] == pytest.approx(want)


# ---------------------------------------------------------------- evaluation


def test_holm_and_precision():
    p = pd.Series([0.01, 0.04, np.nan, 0.03])
    np.testing.assert_allclose(evaluate.holm(p).to_numpy(), [0.03, 0.06, np.nan, 0.06])
    y, call = np.array([1.0, -1.0, 1.0, -1.0]), np.array([1.0, 1.0, 1.0, -1.0])
    assert evaluate.precision(y, call, 1) == pytest.approx(2 / 3) and evaluate.precision(y, call, -1) == 1.0
    assert np.isnan(evaluate.precision(y, np.ones(4), -1))


def test_decision_needs_every_condition():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(17, 40))
    parts = [pd.DataFrame({"model": name, "h": h, "fold": np.repeat(np.arange(17), 40), "y": y.ravel(), "m": 0.0,
                           "mu": k * y.ravel()}) for name, k in (("hist_mean", 0.0), ("R0", 0.1), ("R1", 0.05), ("R2-A", 0.2))
             for h in (1, 5)]
    d = evaluate.aggregate(pd.concat(parts).assign(mu_raw=lambda x: x["mu"]))
    assert d["accepted"].dropna().to_dict() == {"R2-A": True, "R0": True, "R1": False}


def test_sparse_forecasts_ignore_labels_that_mature_after_the_origin(real):
    # REQ: RA-SPEC-§3 (label_end), RA-SPEC-§10.3 (settings are fixed before the test window)
    from src.tchin.ra import run as rr

    cfg, ctx, inp = real
    cfg = cfg | {"trials": cfg["trials"][:2]}
    fold, h = ctx.folds[0], 20
    s0, c0 = rr.bounds(fold, cfg)[1:3]
    y = ctx.frame[f"y_h{h}"].to_numpy(float)
    changed = y.copy()
    changed[c0 - h:] = 9.0  # ends on or after the first test origin
    a, b = (rr.run_sparse(rr.VARIANTS["R1-sparse"], inp, [rr.Task("t", h, v)], fold, cfg)[0] for v in (y, changed))
    for c in ("m", "linear", "chin", "trial"):
        np.testing.assert_array_equal(a[c], b[c])
    assert a["chin"].notna().all() and (a["pos"] >= s0).all()


def test_sparse_inner_preprocessing_ignores_future_blocks(real, monkeypatch):
    from src.tchin.ra import run as rr, warmstart as ws

    cfg, ctx, inp = real
    cfg = cfg | {"trials": cfg["trials"][:1]}
    fold = ctx.folds[0]
    task = rr.real_tasks(ctx)[0]
    outer_end = rr.bounds(fold, cfg)[0]
    rows = rr.segment([task], outer_end, cfg).rows[0]
    cutoff = next(part[0] for part in np.array_split(rows, ws.BLOCKS)[1:]
                  if (rows + task.h < part[0]).sum() >= ws.MIN_FIT)
    changed = ctx.frame.copy()
    changed.loc[changed.index[cutoff:outer_end], inp.rep] = 50.0
    other = Inputs(changed, ctx.feature_columns, inp.lookback, "cpu")

    fits = []

    def capture(x, y, keep, alphas):
        if not fits:
            fits.append(x[keep])
        return x.new_zeros(x.shape[1], alphas.numel())

    monkeypatch.setattr(ws, "_lasso", capture)
    first_fits = []
    for inputs in (inp, other):
        rr.run_sparse(rr.VARIANTS["R1-sparse"], inputs, [task], fold, cfg)
        first_fits.append(fits.pop())
    torch.testing.assert_close(*first_fits, rtol=0, atol=0)


# ---------------------------------------------------------------- reduced inputs (approved 2026-12-24)


@pytest.fixture(scope="module", params=["g22", "g22_flow"])
def reduced(request):
    from src.tchin.ra import run as rr

    cfg = rr.load_config(rr.CONFIG.with_name(f"ra_tchin_{request.param}.yaml"))
    try:
        ctx = rr.context(cfg)
    except FileNotFoundError:
        pytest.skip("snapshot is not on this machine")
    return cfg, ctx, rr.make_inputs(ctx, cfg, "cpu")


def test_reduced_inputs_change_nothing_but_the_series(reduced):
    from src.tchin.ra import run as rr

    cfg, ctx, inp = reduced
    base = rr.load_config()
    assert {k for k in base if base[k] != cfg[k]} <= {"snapshot", "domain_pairs"}
    assert inp.p == (28 if cfg["name"] == "g22_flow" else 26)
    assert {n for p in cfg["domain_pairs"] for n in p} <= set(cfg["series"])
    full = rr.context(base)
    for h in ctx.horizons:
        np.testing.assert_array_equal(ctx.frame[f"y_h{h}"], full.frame[f"y_h{h}"])
    a, b = inp.stage(2500), Inputs(full.frame, full.feature_columns, 120, "cpu")
    torch.testing.assert_close(a.z, b.stage(2500).z)  # R0 is the same model on the same inputs
    k = b.layout.names.index("nvda")
    torch.testing.assert_close(a.u[4][:, inp.layout.names.index("nvda")], b.stage(2500).u[4][:, k])


def test_every_reduced_series_reaches_the_model_and_stays_causal(reduced):
    cfg, ctx, inp = reduced
    t, cols = 3000, list(cfg["series"].values())
    late, early = ctx.frame.copy(), ctx.frame.copy()
    late.loc[t + 1:, cols] = 7.7
    early.loc[t, cols] = ctx.frame.loc[t, cols] + 0.01
    early.loc[t, [c + "__mask" for c in cols if c + "__mask" in early]] = 0.0
    u, v, w = (type(inp)(f, ctx.feature_columns, 120, "cpu", cfg["series"]).stage(2500).u[4][t]
               for f in (ctx.frame, late, early))
    torch.testing.assert_close(u, v)
    assert ((w - u).abs().amax(1) > 0).all()


def test_reduced_config_cannot_change_the_rules(tmp_path):
    from src.tchin.ra import run as rr

    p = tmp_path / "c.yaml"
    p.write_text("base: configs/ra_tchin.yaml\nacceptance: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="training window only"):
        rr.load_config(p)


def test_new_runs_use_22_groups_and_their_own_folder():
    from src.tchin.ra import run as rr

    assert rr.default_out(rr.DEFAULT).name == "ra_tchin_g22" and rr.default_out(rr.CONFIG) == rr.OUT
    assert not any("flow" in c for c in rr.load_config(rr.DEFAULT)["series"].values())


@pytest.mark.parametrize("days", [60, 20])
def test_a_shorter_input_uses_exactly_its_days(days):
    from src.tchin.ra import basis

    for r in (4, 8):
        b = basis.box_basis(days, r)
        assert b.shape == (days, r) and {1, 5, 20, days} <= set(b.sum(0).astype(int)) and (b[-1] > 0).any()
        assert np.linalg.matrix_rank(b) == r
    x = np.random.default_rng(0).normal(size=(200, 2))
    y = x.copy()
    y[: 150 - days + 1] = 9.0
    seen = np.ones_like(x, dtype=bool)
    a, c = (basis.project(v, seen, basis.box_basis(days, 8))[150] for v in (x, y))
    np.testing.assert_allclose(a, c)
    y[150 - days + 1] = 9.0
    assert not np.allclose(a, basis.project(y, seen, basis.box_basis(days, 8))[150])


def test_a_training_window_leaves_out_older_rows_only():
    from src.tchin.ra import run as rr

    base = rr.load_config(rr.DEFAULT)
    cfg = rr.load_config(rr.CONFIG.with_name("ra_tchin_g22_train5y.yaml"))
    assert {k for k in cfg if cfg[k] != base.get(k)} == {"name", "train_days"}
    y = np.random.default_rng(0).normal(size=4000)
    a, b = (rr.segment([rr.Task("t", 20, y)], 3000, c) for c in (base, cfg))
    assert b.rows[0][0] == 1750 and b.rows[0][-1] == a.rows[0][-1] == 2979
    np.testing.assert_array_equal(a.level, b.level)  # the served historical mean is the same


def test_scaling_uses_the_training_window_only(reduced):
    _, ctx, inp = reduced
    changed = inp.frame.copy()
    col = "kr_005930_close__ret"
    changed.loc[:1000, col] = changed.loc[:1000, col] * 5
    other = type(inp)(changed, ctx.feature_columns, 120, "cpu", dict(zip(inp.layout.names, inp.rep, strict=True)))
    a, b = (i.stage(2500, fit_start=1250).z[1500:] for i in (inp, other))
    torch.testing.assert_close(a, b)


def test_investor_flows_are_known_one_day_later():
    # REQ: SPEC-§1.2-02, SPEC-§9-05
    from src.tchin.data.investor_flow import flow_features

    days = pd.bdate_range("2010-01-04", periods=60)
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"stck_clpr": 100.0, "acml_vol": 1e6, "acml_tr_pbmn": 1e8} | {
        f"{c}_ntby_tr_pbmn": rng.normal(size=60) for c in ("frgn", "orgn", "fund")}, index=days)
    a = flow_features(raw, days)
    assert a["kr_005930_flow_foreign__1d"][30] == pytest.approx(raw["frgn_ntby_tr_pbmn"].iloc[29] / 100)
    raw.iloc[30:, 3:] = 99.0
    b = flow_features(raw, days)
    pd.testing.assert_frame_equal(a.iloc[:31], b.iloc[:31])
    assert (a.iloc[31] != b.iloc[31]).any() and a["kr_005930_flow_inst__20d__mask"][:20].all()


def test_alpha_is_chosen_from_past_to_future(monkeypatch):
    # REQ: RA-SPEC-§10.3-01, RA-SPEC-§10.3-02
    from src.tchin.ra import warmstart as ws

    calls, real_lasso = [], ws._lasso
    monkeypatch.setattr(ws, "_lasso", lambda x, y, keep, a: calls.append((x, y, keep)) or real_lasso(x, y, keep, a))
    n, h = 1500, 20
    g = torch.Generator().manual_seed(0)
    z, u, y = torch.randn(n, 2, generator=g), torch.randn(n, 3, 4, generator=g), torch.randn(n, generator=g)
    days = np.arange(n) + 500
    ws.lasso_cv(z, u, torch.tensor([[0, 1]]), y, days, h)
    first, calls[:] = list(calls), []
    assert [int(k.sum()) for *_, k in first] == [300 - h, 600 - h, 900 - h, 1200 - h, n]
    assert all(k[: int(k.sum())].all() for *_, k in first)
    z[600:], u[600:], y[600:] = 50.0, -50.0, 50.0  # the first two fits end before this day
    ws.lasso_cv(z, u, torch.tensor([[0, 1]]), y, days, h)
    for (x0, y0, k), (x1, y1, _) in zip(first[:2], calls[:2], strict=True):
        torch.testing.assert_close(x0[k], x1[k])
        torch.testing.assert_close(y0[k], y1[k])
    with pytest.raises(ValueError, match="earlier rows"):
        ws.lasso_cv(z[:150], u[:150], torch.tensor([[0, 1]]), y[:150], days[:150], h)
