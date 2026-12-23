"""Task 8: baseline interface and batch-1 P0 models (synthetic data only).

# REQ: SPEC-§8.2-01, PAPER-§7.1-08, SPEC-§1.2-06, PAPER-§2.2-04
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from arch import arch_model
from statsmodels.tsa.api import VAR as SMVAR

from src.tchin.evaluation.calibration import Dist, crps
from src.tchin.models.baselines import (
    BATCH1,
    ResidualT,
    build_baseline,
    fit_residual_t,
    lag_matrix,
    load_baseline_config,
    prepare_X,
    slice_block,
)
from src.tchin.models.baselines.base import TARGET_RET
from src.tchin.models.baselines.deep import BATCH2
from src.tchin.models.baselines.econometric import VARModel

N, N_TRAIN = 300, 200
TUNABLE = ("elastic_net", "arimax", "var", "garch_t", "lgbm", "xgb")


def _synthetic(n=N, seed=0):
    """AR(1) Samsung daily log returns plus a few feature/mask/age columns; y_h = forward sums."""
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = 0.3 * r[t - 1] + 0.02 * rng.standard_normal()
    level = 1300 + np.cumsum(rng.standard_normal(n))
    df = pd.DataFrame(
        {
            TARGET_RET: r,
            f"{TARGET_RET}__mask": np.zeros(n, dtype="int8"),
            "kr_005930_close__age": np.zeros(n),
            "us_x_close__ret": 0.5 * np.roll(r, 1) + 0.01 * rng.standard_normal(n),
            "us_x_close__ret__mask": np.zeros(n, dtype="int8"),
            "fx_level": level,
            "fx_level__mask": np.zeros(n, dtype="int8"),
            "fx_level__age": rng.integers(0, 3, n).astype(float),
        }
    )
    df.loc[:39, "fx_level"] = np.nan
    df.loc[:39, "fx_level__mask"] = 1
    feats = list(df.columns)
    rs = pd.Series(r)
    for h in (1, 5, 20):
        df[f"y_h{h}"] = sum(rs.shift(-k) for k in range(1, h + 1))
    return df, feats


def _train_test(h, df=None, feats=None, name=None):
    if df is None:
        df, feats = _synthetic()
    # garch_t takes the unwinsorized input (REQ: SPEC-§1.2-06, SPEC-§8.2-01)
    X = prepare_X(df[feats], train_index=df.index[:N_TRAIN], winsorize=name != "garch_t")
    y = df[f"y_h{h}"].copy()
    y.iloc[N_TRAIN - h:] = np.nan  # label expiry: t + h must be inside the train segment
    return X, y


@pytest.mark.parametrize("h", [1, 5])
@pytest.mark.parametrize("name", BATCH1)
def test_all_batch1_build_and_predict(name, h):
    X, y = _train_test(h, name=name)
    params = load_baseline_config().models[name][0]
    model = build_baseline(name, params)
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    full = model.predict(X)  # contiguous block: earlier rows are history, one row per X row
    assert isinstance(full, Dist)
    assert full.loc.shape == (N,)
    dist = Dist(full.family, full.loc[N_TRAIN:], np.broadcast_to(full.scale, full.loc.shape)[N_TRAIN:],
                None if full.df is None else np.broadcast_to(full.df, full.loc.shape)[N_TRAIN:])
    assert np.all(np.isfinite(dist.loc))
    assert np.all(dist.scale > 0)
    assert model.dist_source in ("native", "residual_t")
    assert isinstance(model.converged_, bool)
    assert np.isfinite(crps(y.iloc[N_TRAIN:].fillna(0.0), dist))


def test_every_config_builds_unfitted():
    cfg = load_baseline_config()
    for name in BATCH1:
        for params in cfg.models[name]:
            assert build_baseline(name, params).name == name


def test_dist_source_tags():
    cfg = load_baseline_config()
    native = {"arimax", "garch_t"}
    for name in BATCH1:
        model = build_baseline(name, cfg.models[name][0])
        expected = "native" if name in native else "residual_t"
        assert model.dist_source == expected
        assert isinstance(model, ResidualT) == (expected == "residual_t")


def test_prepare_X_uses_train_stats_only():
    df, feats = _synthetic()
    train = df.index[:N_TRAIN]
    base = prepare_X(df[feats], train_index=train)
    shocked = df[feats].copy()
    shocked.loc[N_TRAIN:, ["us_x_close__ret", "fx_level"]] = 1e9
    out = prepare_X(shocked, train_index=train)
    pd.testing.assert_frame_equal(base.loc[train], out.loc[train])
    # train rows standardized with train stats, NaN -> 0, masks untouched
    tr = base.loc[train]
    assert abs(tr["us_x_close__ret"].mean()) < 1e-9
    assert tr["us_x_close__ret"].std(ddof=0) == pytest.approx(1.0)
    assert not base.isna().any().any()
    assert (base.loc[:39, "fx_level"] == 0).all()
    pd.testing.assert_series_equal(base["fx_level__mask"], df["fx_level__mask"], check_dtype=False)
    assert base.loc[train, "fx_level__age"].std(ddof=0) == pytest.approx(1.0)  # ages are standardized too


def test_prepare_X_zero_variance_and_untrained_columns():
    df, feats = _synthetic()
    df["const"] = 5.0
    df["late"] = np.where(df.index >= N_TRAIN, 1234.0, np.nan)  # no train observation at all
    X = prepare_X(df[feats + ["const", "late"]], train_index=df.index[:N_TRAIN])
    assert (X["const"] == 0).all()  # std set to 1, centered on train mean
    assert (X["late"] == 0).all()   # no train information: carries nothing


def _winsor_frame(confirm_value=1000.0):
    # train: 999 zeros and one 1 (near-constant); confirm rows carry an extreme value
    n_train, n_conf = 1000, 20
    v = np.zeros(n_train + n_conf)
    v[500] = 1.0
    v[n_train:] = confirm_value
    df = pd.DataFrame({"x": v, "x__mask": np.zeros(len(v), dtype="int8"),
                       "x__age": np.r_[np.arange(n_train) % 3, np.full(n_conf, 50.0)].astype(float)})
    return df, df.index[:n_train]


def test_prepare_x_winsorizes_with_train_quantiles():
    # REQ: SPEC-§1.2-06, PAPER-§2.2-04 (winsorization bounds fit on the training fold only)
    df, train = _winsor_frame()
    X = prepare_X(df, train_index=train)
    conf = X.drop(index=train)
    for col in ("x", "x__age"):
        assert conf[col].abs().max() <= X.loc[train, col].max() + 1e-12, col
    meta = X.attrs["prepare_X"]
    tr = df.loc[train]
    for col in ("x", "x__age"):
        assert meta["clip_lo"][col] == pytest.approx(float(np.nanquantile(tr[col], 0.005)))
        assert meta["clip_hi"][col] == pytest.approx(float(np.nanquantile(tr[col], 0.995)))
        clipped = tr[col].clip(meta["clip_lo"][col], meta["clip_hi"][col])
        assert meta["mean"][col] == pytest.approx(float(clipped.mean()))
        std = float(clipped.std(ddof=0))
        assert meta["std"][col] == pytest.approx(std if std > 0 else 1.0)
    assert "x__mask" not in meta["clip_lo"]
    assert (X["x__mask"] == 0).all()


def test_prepare_x_clip_bounds_train_only():
    # REQ: SPEC-§1.2-06, PAPER-§2.2-04
    a = prepare_X(*_winsor_frame(1000.0)).attrs["prepare_X"]
    b = prepare_X(*_winsor_frame(-5e6)).attrs["prepare_X"]
    for key in ("clip_lo", "clip_hi", "mean", "std"):
        assert a[key] == b[key], key


@pytest.mark.parametrize("name,params", [
    ("lgbm", {"num_leaves": 7, "learning_rate": 0.1, "n_estimators": 30, "min_child_samples": 20,
              "subsample": 0.7, "colsample_bytree": 0.5}),
    ("xgb", {"max_depth": 2, "learning_rate": 0.1, "n_estimators": 30, "min_child_weight": 1,
             "subsample": 0.7, "colsample_bytree": 0.5}),
])
def test_tree_models_average_three_seeds(name, params):
    # REQ: SPEC-§8.2-11 (at least 3 seeds): the model's point forecast is the mean of the per-seed forecasts
    X, y = _train_test(5)
    model = build_baseline(name, {**params, "seeds": [0, 1, 2]})
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    loc = model.predict(X).loc
    singles = []
    for s in (0, 1, 2):
        m = build_baseline(name, {**params, "seed": s})
        m.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
        singles.append(m.predict(X).loc)
    singles = np.vstack(singles)
    assert not np.allclose(singles[0], singles[1], equal_nan=True)  # seeds really differ
    np.testing.assert_allclose(loc, singles.mean(axis=0), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(model.predict_seed_points(X), singles, rtol=1e-12, atol=1e-15)
    assert model.seeds == (0, 1, 2)
    assert model.converged_ is True


def test_tree_models_default_to_config_seeds():
    cfg = load_baseline_config()
    # DEVIATIONS SPEC-§8.2-11 (2026-12-23): batch-1 trees run one seed; the N-seed path is pinned by other tests
    assert cfg.seeds == {"lgbm": (0,), "xgb": (0,)}
    for name in ("lgbm", "xgb"):
        assert all("seed" not in c for c in cfg.models[name])
        assert build_baseline(name, cfg.models[name][0]).seeds == (0,)
    assert build_baseline("elastic_net", cfg.models["elastic_net"][0]).seeds == (0,)
    assert build_baseline("rw", {}).seeds == ()
    with pytest.raises(ValueError):
        build_baseline("lgbm", {**cfg.models["lgbm"][0], "seed": 0, "seeds": [0, 1]})


def test_same_feature_matrix_for_all():
    cfg = load_baseline_config()
    seen = set()
    for name in BATCH1:
        X, y = _train_test(5, name=name)  # same columns; garch_t's values are only unclipped
        model = build_baseline(name, cfg.models[name][0])
        model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
        seen.add(tuple(model.input_columns_))
    assert len(seen) == 1
    assert seen.pop() == tuple(X.columns)


def test_grid_budget_equal():
    cfg = load_baseline_config()
    assert set(cfg.models) == set(BATCH1) | set(BATCH2)
    for name in (*TUNABLE, *BATCH2):  # equal tuning budget for the deep models too
        assert len(cfg.models[name]) == 6, name
    for name in ("rw", "hist_mean"):
        assert cfg.models[name] == [{}], name
    assert cfg.lookback == 60
    assert max(cfg.lags) < cfg.lookback
    assert max(c["p"] for c in cfg.models["var"]) <= cfg.lookback


def test_rw_predicts_zero():
    X, y = _train_test(5)
    model = build_baseline("rw", {})
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    assert np.all(model.predict(slice_block(X, N_TRAIN, None)).loc == 0.0)


def test_hist_mean_train_only():
    X, y = _train_test(5)
    model = build_baseline("hist_mean", {})
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    expected = y.iloc[:N_TRAIN].mean()
    assert np.allclose(model.predict(slice_block(X, N_TRAIN, None)).loc, expected)
    y2 = y.copy()
    y2.iloc[N_TRAIN:] = 99.0  # future labels never reach fit
    model2 = build_baseline("hist_mean", {})
    model2.fit(slice_block(X, 0, N_TRAIN), y2.iloc[:N_TRAIN])
    assert np.allclose(model2.predict(slice_block(X, N_TRAIN, None)).loc, expected)


def test_lag_matrix_no_future():
    X, _ = _train_test(1)
    lags = load_baseline_config().lags
    base = lag_matrix(X, lags)
    t = 150
    X2 = X.copy()
    X2.iloc[t + 1:] = 777.0
    after = lag_matrix(X2, lags)
    pd.testing.assert_frame_equal(base.iloc[: t + 1], after.iloc[: t + 1])
    assert base.shape[1] == len(lags) * X.shape[1]
    # lag l at row t is row t - l
    col = X.columns[0]
    assert base[f"{col}__lag4"].iloc[t] == X[col].iloc[t - 4]


@pytest.mark.parametrize("name", ["elastic_net", "var", "garch_t", "lgbm", "xgb", "arimax"])
def test_predict_row_unaffected_by_later_rows(name):
    X, y = _train_test(5, name=name)
    model = build_baseline(name, load_baseline_config().models[name][0])
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    a = model.predict(X).loc[: N_TRAIN + 50]
    X2 = X.copy()
    X2.iloc[N_TRAIN + 50:] = 5.0
    b = model.predict(X2).loc[: N_TRAIN + 50]
    np.testing.assert_allclose(a, b)


GAP_TRAIN, GAP_END = 150, 170  # train rows [0, 150), purge gap [150, 170), evaluated rows [170, 300)


@pytest.mark.parametrize("name", ["elastic_net", "lgbm", "xgb", "var", "garch_t"])
def test_gap_rows_are_real_history(name):
    df, feats = _synthetic()
    X = prepare_X(df[feats], train_index=df.index[:GAP_TRAIN], winsorize=name != "garch_t")
    y = df["y_h5"].copy()
    y.iloc[GAP_TRAIN - 5:] = np.nan
    model = build_baseline(name, load_baseline_config().models[name][-1])
    model.fit(slice_block(X, 0, GAP_TRAIN), y.iloc[:GAP_TRAIN])
    full = model.predict(X).loc[GAP_END:]  # full contiguous block, gap rows included
    if name == "garch_t":
        z = X[TARGET_RET].to_numpy()
        cfg = load_baseline_config().models[name][-1]
        am = arch_model(z, mean="Constant", vol="GARCH", p=cfg["p"], q=cfg["q"], dist="t", rescale=False)
        fc = am.fix(model.params_).forecast(horizon=5, start=0, reindex=False)
        mu = X.attrs["prepare_X"]["mean"][TARGET_RET]
        sd = X.attrs["prepare_X"]["std"][TARGET_RET]
        expected = 5 * (mu + sd * fc.mean.to_numpy()[GAP_END:, 0])
    else:
        ctx = 60  # >= max lag 59 and >= VAR p - 1
        expected = model.predict(slice_block(X, GAP_END - ctx, None)).loc[ctx:]  # contiguous-history path
    np.testing.assert_allclose(full, expected, rtol=1e-10, atol=1e-12)
    assert np.all(np.isfinite(full))
    # the old stored-tail shortcut (train rows glued to the post-gap block) is refused
    glued = pd.concat([X.iloc[:GAP_TRAIN], X.iloc[GAP_END:]])
    with pytest.raises(ValueError, match="contiguous"):
        model.predict(glued)


def test_lag_models_nan_without_history():
    X, y = _train_test(1)
    model = build_baseline("elastic_net", load_baseline_config().models["elastic_net"][0])
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    loc = model.predict(slice_block(X, N_TRAIN, None)).loc
    assert np.all(np.isnan(loc[:59])) and np.all(np.isfinite(loc[59:]))


def test_converged_flags_closed_form_true():
    X, y = _train_test(5)
    for name in ("rw", "hist_mean", "var", "lgbm", "xgb"):
        model = build_baseline(name, load_baseline_config().models[name][0])
        model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
        assert model.converged_ is True
        assert model.n_iter_ is not None


def test_arimax_non_convergence_flagged_not_raised():
    X, y = _train_test(1)
    model = build_baseline("arimax", {"p": 2, "q": 2, "maxiter": 1})
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing may escape: the flag carries it
        model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    assert model.converged_ is False
    assert model.n_iter_ >= 0
    assert np.all(np.isfinite(model.predict(X).loc[N_TRAIN:]))


def test_elastic_net_non_convergence_flagged_not_printed():
    X, y = _train_test(1)
    model = build_baseline("elastic_net", {"alpha": 1e-4, "l1_ratio": 0.1, "max_iter": 1, "seed": 0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    assert model.converged_ is False
    assert model.n_iter_ == 1
    good = build_baseline("elastic_net", load_baseline_config().models["elastic_net"][-1])
    good.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    assert good.converged_ is True


def test_elastic_net_max_iter_in_config():
    assert all(c["max_iter"] == 20000 for c in load_baseline_config().models["elastic_net"])


def test_residual_t_external_residuals_override():
    X, y = _train_test(5)
    model = build_baseline("rw", {})
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    assert model.residual_source_ == "in_sample"
    in_sample = (model.scale_, model.df_)
    oos = np.random.default_rng(3).standard_t(4, 20000) * 0.05
    model.set_residuals(oos)
    assert model.residual_source_ == "external"
    assert (model.scale_, model.df_) != in_sample
    assert (model.scale_, model.df_) == fit_residual_t(oos)
    assert model.scale_ == pytest.approx(0.05, rel=0.1) and model.df_ > 2.05
    dist = model.predict(X)
    assert np.all(dist.scale == model.scale_) and np.all(dist.df == model.df_)


def test_var_matches_statsmodels_forecast_sum():
    h, p = 5, 2
    X, y = _train_test(h)
    model = VARModel(p=p, horizon=h)
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    E = X[model.endog_columns_].to_numpy()
    sm = SMVAR(E[:N_TRAIN]).fit(p, trend="c")
    np.testing.assert_allclose(model.B_, sm.params, rtol=1e-6, atol=1e-10)
    mu = X.attrs["prepare_X"]["mean"][TARGET_RET]
    sd = X.attrs["prepare_X"]["std"][TARGET_RET]
    pred = model.predict_point(X)
    for t in (N_TRAIN, N_TRAIN + 37, N - 1):
        path = sm.forecast(E[t - p + 1:t + 1], steps=h)
        assert pred[t] == pytest.approx(h * mu + sd * path[:, 0].sum(), rel=1e-8, abs=1e-12)


def test_residual_t_df_above_two():
    rng = np.random.default_rng(1)
    for resid in (rng.standard_cauchy(2000) * 0.01, rng.normal(0, 0.02, 2000), rng.standard_t(4, 2000)):
        scale, df = fit_residual_t(resid)
        assert scale > 0
        assert df > 2.05
    scale, df = fit_residual_t(rng.standard_t(4, 20000) * 0.03)
    assert 3.0 < df < 6.0
    assert scale == pytest.approx(0.03, rel=0.1)


def test_var_singular_case():
    X, y = _train_test(5)
    X = X.copy()
    X["dup__ret"] = X[TARGET_RET]           # perfectly collinear endogenous series
    X["zero__ret"] = 0.0
    model = VARModel(p=3)
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN].rename("y_h5"))
    pred = model.predict_point(X)
    assert np.all(np.isnan(pred[:2])) and np.all(np.isfinite(pred[2:]))
    assert TARGET_RET in model.endog_columns_
    assert not any(c.endswith(("__mask", "__age")) for c in model.endog_columns_)


def test_garch_h_day_variance_is_sum_of_steps():
    h = 5
    X, y = _train_test(h, name="garch_t")
    model = build_baseline("garch_t", {"p": 1, "q": 1})
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    dist = model.predict(X)
    implied_var = dist.scale**2 * dist.df / (dist.df - 2)
    # independent recomputation: arch step variances on the same z path, summed, mapped back to returns
    z = X[TARGET_RET].to_numpy()
    am = arch_model(z, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False)
    fc = am.fix(model.params_).forecast(horizon=h, start=0, reindex=False)
    step_var = fc.variance.to_numpy()
    sd = X.attrs["prepare_X"]["std"][TARGET_RET]
    np.testing.assert_allclose(implied_var, sd**2 * step_var.sum(axis=1), rtol=1e-8)
    assert np.all(dist.df == model.params_["nu"])


def test_arimax_rows_inside_training_are_not_predicted():
    X, y = _train_test(1)
    model = build_baseline("arimax", {"p": 1, "q": 0})
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    block = slice_block(X, N_TRAIN - 10, None)
    dist = model.predict(block)
    inside = np.asarray(block.index <= y.iloc[:N_TRAIN].last_valid_index())
    assert inside.sum() == 9
    # rows up to the last training label get no prediction: no one-step use of unrealized labels
    assert np.all(np.isnan(dist.loc[inside]))
    assert np.all(np.isfinite(dist.loc[~inside]))


# ---------------------------------------------------------------- fix round 2


def _arimax_synthetic(n=1500, phi=0.7, seed=5):
    """Known regression with AR(1) errors on prepared exog: y = c + X beta + u, u_t = phi u_{t-1} + e_t."""
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame({TARGET_RET: rng.normal(size=n), "a__ret": rng.normal(size=n),
                        "b__ret": rng.normal(size=n)})
    X = prepare_X(raw, train_index=raw.index)
    beta = np.array([0.5, -0.3, 0.2])
    u = np.zeros(n)
    e = rng.normal(size=n)
    for t in range(1, n):
        u[t] = phi * u[t - 1] + e[t]
    y = pd.Series(0.1 + X.to_numpy() @ beta + u, index=X.index, name="y_h1")
    y.iloc[[100, 101, 700]] = np.nan  # masked labels inside the span
    return X, y, beta


def test_arimax_fgls_recovers_beta_and_ar():
    X, y, beta = _arimax_synthetic()
    model = build_baseline("arimax", {"p": 1, "q": 0})
    model.fit(X, y)
    np.testing.assert_allclose(model.beta_, beta, atol=0.06)
    assert model.const_ == pytest.approx(0.1, abs=0.25)
    assert model.arma_params_[0] == pytest.approx(0.7, abs=0.05)
    assert model.converged_ is True
    assert 1 <= model.n_iter_ <= 20


def test_arimax_fgls_loglik_not_below_ols_arma():
    for p, q in ((1, 0), (2, 1)):
        X, y, _ = _arimax_synthetic(phi=0.6, seed=7)
        model = build_baseline("arimax", {"p": p, "q": q})
        model.fit(X, y)
        assert model.loglik_ >= model.loglik_ols_arma_ - 1e-8


def test_arma_whitening_matches_statsmodels_loglik():
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    from src.tchin.models.baselines.econometric import arma_whiten

    rng = np.random.default_rng(2)
    u = rng.normal(size=400).cumsum() * 0.05 + rng.normal(size=400)
    u[[10, 11, 250]] = np.nan
    params = np.array([0.5, -0.2, 0.3, 1.3])  # ar1, ar2, ma1, sigma2
    _, ll = arma_whiten(u[:, None], ar=params[:2], ma=params[2:3], sigma2=params[3])
    ref = SARIMAX(u, order=(2, 0, 1), trend="n").loglike(params)
    assert ll[0] == pytest.approx(ref, rel=1e-9)


def test_arimax_outer_loop_cap_flags_non_convergence():
    X, y, _ = _arimax_synthetic()
    model = build_baseline("arimax", {"p": 1, "q": 0, "max_outer": 1})
    model.fit(X, y)
    assert model.n_iter_ == 1
    assert model.converged_ is False


def test_garch_same_block_start_is_deterministic():
    X, y = _train_test(5, name="garch_t")
    model = build_baseline("garch_t", {"p": 1, "q": 1})
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    a, b = model.predict(X), model.predict(X)
    np.testing.assert_array_equal(a.loc, b.loc)
    np.testing.assert_array_equal(a.scale, b.scale)
    np.testing.assert_array_equal(a.df, b.df)


def test_elastic_net_random_selection_seeded():
    X, y = _train_test(5)
    params = load_baseline_config().models["elastic_net"][0]
    m1, m2 = build_baseline("elastic_net", params), build_baseline("elastic_net", params)
    m1.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    m2.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    est = m1.model.model_
    assert est.selection == "random" and est.random_state == params["seed"]
    np.testing.assert_array_equal(m1.predict(X).loc, m2.predict(X).loc)


# ---------------------------------------------------------------- fix round 3


def test_glued_block_through_reset_index_is_refused():
    X, y = _train_test(5)
    model = build_baseline("elastic_net", load_baseline_config().models["elastic_net"][0])
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    glued = pd.concat([slice_block(X, 0, 150), slice_block(X, 170, None)])
    for bad in (glued, glued.reset_index(drop=True),
                pd.concat([X.iloc[:150], X.iloc[170:]]).reset_index(drop=True)):
        with pytest.raises(ValueError, match="contiguous"):
            model.predict(bad)


def test_plain_slicing_loses_alignment_and_raises():
    X, _ = _train_test(5)
    from src.tchin.models.baselines.base import check_contiguous

    for bad in (X.iloc[10:50], X.loc[10:49], X.iloc[::-1], X.iloc[np.r_[0:10, 20:30]].reset_index(drop=True)):
        with pytest.raises(ValueError, match="contiguous"):
            check_contiguous(bad)
    blk = slice_block(X, 10, 50)
    np.testing.assert_array_equal(check_contiguous(blk), np.arange(10, 50))
    np.testing.assert_array_equal(check_contiguous(slice_block(blk, 5, 15)), np.arange(15, 25))
    np.testing.assert_array_equal(check_contiguous(blk[list(X.columns[:3])].copy()), np.arange(10, 50))
    pd.testing.assert_frame_equal(blk, X.iloc[10:50])  # same data as plain slicing


def test_garch_later_block_start_is_refused():
    X, y = _train_test(5, name="garch_t")
    model = build_baseline("garch_t", {"p": 1, "q": 1})
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    assert model.start_pos_ == 0
    with pytest.raises(ValueError, match="training start"):
        model.predict(slice_block(X, 10, None))
    with pytest.raises(ValueError, match="training start"):
        model.predict(slice_block(X, N_TRAIN, None))
    model.predict(X)  # same start as the fit block: allowed


def test_residual_t_refit_resets_external_residuals():
    X, y = _train_test(5)
    model = build_baseline("rw", {})
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
    model.set_residuals(np.random.default_rng(0).normal(0, 0.05, 500))
    assert model.residual_source_ == "external"
    model.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])  # a refit after set_residuals discards them
    assert model.residual_source_ == "in_sample"


def test_garch_input_not_winsorized():
    # REQ: SPEC-§1.2-06, SPEC-§8.2-01 — garch_t models its own return series without the winsorization clip:
    # an extreme train return must change the fitted volatility versus the same series with that point clipped.
    df, feats = _synthetic()
    df.loc[100, TARGET_RET] = 0.4  # ~20 sd shock inside train
    lo, hi = np.nanquantile(df.loc[: N_TRAIN - 1, TARGET_RET], [0.005, 0.995])
    clipped = df.copy()
    clipped.loc[100, TARGET_RET] = float(np.clip(0.4, lo, hi))
    y = df["y_h5"].copy()
    y.iloc[N_TRAIN - 5:] = np.nan

    def fitted(frame, **kw):
        X = prepare_X(frame[feats], train_index=frame.index[:N_TRAIN], **kw)
        m = build_baseline("garch_t", {"p": 1, "q": 1})
        m.fit(slice_block(X, 0, N_TRAIN), y.iloc[:N_TRAIN])
        return X, m

    X_raw, raw = fitted(df, winsorize=False)
    _, clip = fitted(clipped, winsorize=False)
    assert X_raw.attrs["prepare_X"]["winsorized"] is False
    assert X_raw[TARGET_RET].iloc[100] > 10  # the shock reaches the model unclipped (standardized units)
    s_raw = raw.predict(X_raw).scale[N_TRAIN:]
    s_clip = clip.predict(prepare_X(clipped[feats], train_index=clipped.index[:N_TRAIN], winsorize=False)).scale[N_TRAIN:]
    assert not np.allclose(raw.params_.to_numpy(), clip.params_.to_numpy())
    assert not np.allclose(s_raw, s_clip)
    # the shared (winsorized) matrix is refused on garch_t's path
    X_w = prepare_X(df[feats], train_index=df.index[:N_TRAIN])
    with pytest.raises(ValueError, match="winsorize=False"):
        build_baseline("garch_t", {"p": 1, "q": 1}).fit(slice_block(X_w, 0, N_TRAIN), y.iloc[:N_TRAIN])
