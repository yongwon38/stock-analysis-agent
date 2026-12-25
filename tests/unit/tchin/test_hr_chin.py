"""HR-CHIN: honest out-of-fold walk, fallback, ledger, selection, panel (HR-SPEC §11.3 list of tests)."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.tchin.hr import core, panel, single, solvers
from src.tchin.hr.features import Designs, purify
from src.tchin.ra import run as rr
from src.tchin.ra.features import Inputs

N = 1300


@pytest.fixture(scope="module")
def cfg():
    c = rr.load_config(Path("configs/hr_chin.yaml"))
    return c | {"grid": {"first_block": 300, "step": 100, "first_test": 800, "min_rows": 100}, "anchor_min_labels": 60,
                "selection": c["selection"] | {"block_days": {1: 100, 5: 100}}}


def make_frame(seed=0):
    series = rr.load_config(Path("configs/ra_tchin_g22.yaml"))["series"]
    rng = np.random.default_rng(seed)
    f = pd.DataFrame(index=range(N))
    for c in series.values():
        x = rng.normal(0, 0.02, N)
        f[c] = np.exp(rng.normal(3, 0.2, N)) if c == "index_vix_close" else x
        miss = rng.random(N) < 0.03
        f[c + "__mask"], f.loc[miss, c] = miss.astype(float), np.nan
        f[c.rsplit("__", 1)[0] + "__age"] = np.where(miss, 1.0, 0.0)
    f["kr_005930__rv20"] = pd.Series(rng.normal(0, 0.02, N)).rolling(20, min_periods=1).std().bfill()
    columns = [c for c in f if not c.endswith("__age")]
    return f, columns, series


def designs(cfg, frame=None):
    f, columns, series = make_frame()
    return Designs(Inputs(f if frame is None else frame, columns, 120, "cpu", series), cfg)


@pytest.fixture(scope="module")
def ds(cfg):
    return designs(cfg)


@pytest.fixture(scope="module")
def planted(ds):
    u = ds.stage(800)[1]
    pair = u[:, ds.at["nvda"], 1] * u[:, ds.at["usd_krw"], 1]
    y = 0.02 * (0.5 * pair / pair.std() + np.random.default_rng(1).standard_normal(N))
    y[:119] = np.nan
    return core.Series(1, ["pair", "flip"], np.stack([y, -y])), pair


@pytest.fixture(scope="module")
def chain(planted, ds, cfg):
    sr, done = planted[0], {}
    for name in ("H0", "H1", "H2", "H2-enet", "H2-glasso", "H3"):
        low = single.BASE[name]
        done[name], D, level = single.run_stage(name, sr, done[low] if low else None, ds, cfg)
    return done, level


def test_designs_do_not_read_the_future(cfg, ds):
    f, _, _ = make_frame()
    g = pd.DataFrame(index=f.index)
    for c in f:  # column by column: RA's input code needs the unconsolidated layout the real frame has
        x = f[c].to_numpy().copy()
        x[901:] = x[901:] * 7 + 3
        g[c] = x
    other = designs(cfg, g)
    for name in ("linear", "spline:4", "pair:20", "lag:4", "regime:all"):
        np.testing.assert_allclose(ds.get(name, 900)[0][:901], other.get(name, 900)[0][:901], atol=1e-10, err_msg=name)


def test_forecasts_do_not_read_later_labels(planted, ds, cfg):
    sr = planted[0]
    y = sr.y.copy()
    y[:, 899:] = 5.0  # with h = 5 the label of day 895 ends on day 900: rows from 895 on are unknown at the block start
    a, b = core.Series(5, sr.keys, sr.y), core.Series(5, sr.keys, y)
    low = [single.run_stage("H0", s, None, ds, cfg)[0] for s in (a, b)]
    top = [single.run_stage("H2", s, q, ds, cfg)[0] for s, q in zip((a, b), low)]
    for p, q in (low, top):
        np.testing.assert_array_equal(p.served[:, :900], q.served[:, :900])
    y2 = sr.y.copy()
    y2[:, 895:] = 5.0
    c = single.run_stage("H0", core.Series(5, sr.keys, y2), None, ds, cfg)[0]
    np.testing.assert_array_equal(c.served[:, 900:1000], low[0].served[:, 900:1000])


def test_train_rows_are_purged():
    ok = np.ones(50, bool)
    rows = core.train_rows(ok, 30, 5)
    assert rows.max() == 24 and rows.max() + 5 < 30
    assert core.train_rows(ok, 30, 5, 10).min() == 20
    w = core.decay_weights(np.array([19, 29]), 30, 10)
    assert w[1] == 1 and w[0] == pytest.approx(0.5)


def test_pair_column_is_the_exact_product_and_groups_match(ds):
    x, names, groups = ds.get("pair:10", 800)
    u = ds.stage(800)[1]
    k = names.index("nvda*usd_krw")
    np.testing.assert_array_equal(x[:, k], u[:, ds.at["nvda"], 1] * u[:, ds.at["usd_krw"], 1])
    assert x.shape[1] == len(names) == len(groups) == 12
    lag = ds.get("lag:4", 800)
    assert len(lag[1]) == 20 * 16 + 6 and len(set(lag[1])) == len(lag[1])


def test_lag_window_is_the_past_mean(ds):
    raw = ds.inp.frame[ds.inp.rep[ds.at["nvda"]]].to_numpy()
    want = pd.Series(raw).rolling(5, min_periods=1).sum().to_numpy()
    got = ds.stage(800)[1][:, ds.at["nvda"], 1]
    full = pd.Series(raw).notna().rolling(5).sum().to_numpy() == 5
    full[:119] = False
    assert np.corrcoef(want[full], got[full])[0, 1] > 0.99


def test_planted_pair_is_found_and_the_sign_flips(chain, planted):
    done, _ = chain
    sr, pair = planted
    at = slice(900, N)
    st = done["H2"]
    assert np.corrcoef(st.d[0, at], pair[at])[0, 1] > 0.8
    np.testing.assert_allclose(st.d[0, at], -st.d[1, at], atol=1e-9)
    e = lambda m: ((sr.y[0, at] - m[0, at]) ** 2).sum()  # noqa: E731
    assert e(st.served) < e(st.base)


def test_lambda_zero_returns_the_lower_stage_exactly(chain, planted, ds, cfg):
    done, level = chain
    for st in done.values():
        off = np.zeros(N, bool)
        for k, v in enumerate(core.starts(cfg, N)):
            if st.lam[0, k] == 0:
                off[v:v + 100] = True
        assert off.any()
        np.testing.assert_array_equal(st.served[0, off], st.base[0, off])
    assert core.shrinkage(np.array([1.0, -1.0]), np.array([-1.0, 1.0]), 0) == 0
    assert core.shrinkage(np.array([]), np.array([]), 0) == 0
    assert core.shrinkage(np.ones(3), np.zeros(3), 0) == 0


def test_too_short_history_keeps_the_lower_stage(ds, cfg):
    y = np.full((1, N), np.nan)
    y[0, 1000:] = np.random.default_rng(2).normal(size=N - 1000)
    st, D, level = single.run_stage("H2", core.Series(1, ["short"], y), None, ds, cfg)
    assert np.isnan(D[:, :, :1100]).all() and (st.lam[:, :9] == 0).all()
    np.testing.assert_array_equal(st.served[0, :1100], level[0, :1100])


def test_ledger_terms_add_up(planted, ds, cfg):
    from src.tchin.hr.evaluate import ledger
    one, done = core.Series(1, ["pair"], planted[0].y[:1]), {}
    for name in ("H0", "H1", "H2", "H2-enet", "H2-glasso", "H3"):
        low = single.BASE[name]
        done[name], _, _ = single.run_stage(name, one, done[low] if low else None, ds, cfg)
        terms, gap = ledger(name, done[name], one, ds, cfg)
        assert gap < 1e-8 and len(terms) > 0, name


def test_same_seed_same_network(planted, ds, cfg):
    c = cfg | {"neural": cfg["neural"] | {"max_steps": 20}, "grid": cfg["grid"] | {"first_block": 1200}}
    one = core.Series(1, ["pair"], planted[0].y[:1])
    level = core.block_level(one.y, 1, c)
    a, b = (single.walk("H1-nn", one, level, ds, c)[0] for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_selection_reads_only_labels_before_the_end(cfg):
    rng = np.random.default_rng(0)
    b2 = rng.chisquare(1, 1000)
    e2 = np.stack([b2 * 1.1, b2 * 0.9, b2 * 1.0])
    e2[:, :300] = np.nan
    late = e2.copy()
    late[0, 795:] = 0
    size = [(1,), (2,), (3,)]
    for m in ("original", "se0", "se1"):
        assert core.select(e2, b2, 5, 800, cfg, m, 2, size) == core.select(late, b2, 5, 800, cfg, m, 2, size) == 1
    assert core.select(e2, b2, 5, 500, cfg, "se1", 2, size) == 2  # fewer than three past blocks: the fixed setting
    assert core.select(e2, b2, 5, 800, cfg, "fixed", 0, size) == 0


def test_solvers_match_reference():
    from sklearn.linear_model import ElasticNet
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(300, 6)), rng.normal(size=300)
    y += x[:, 0]
    g, c = solvers.gram(x, y[:, None])
    np.testing.assert_allclose(solvers.ridge(g, c, [0.3])[0, :, 0],
                               np.linalg.solve(x.T @ x / 300 + 0.3 * np.eye(6), x.T @ y / 300))
    ref = ElasticNet(alpha=0.05, l1_ratio=0.5, fit_intercept=False, tol=1e-10).fit(x, y).coef_
    np.testing.assert_allclose(solvers.proximal(g, c, 0.05, 0.5)[:, 0], ref, atol=1e-6)
    b = solvers.proximal(g, c, 0.3, 1.0, np.array([0, 0, 1, 1, 2, 2]))[:, 0]
    assert (b[:2] != 0).all() and (b[2:] == 0).all()  # whole groups enter or leave


def test_purified_product_is_free_of_its_mains():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 2000)) + 0.5
    fit = np.arange(1500)
    p = purify(a * b, a, b, fit)
    for m in (a, b, a ** 2, b ** 2, np.ones(2000)):
        assert abs(p[fit] @ m[fit]) / 1500 < 1e-8


# ---------------------------------------------------------------- panel


def test_partial_pooling_solves_the_joint_problem():
    rng = np.random.default_rng(0)
    x, who = rng.normal(size=(400, 3)), rng.integers(0, 4, 400)
    r, w = x @ [1, 0, -1] + (who == 2) * x[:, 1] + rng.normal(size=400), rng.uniform(0.5, 1, 400)
    beta, b = panel.partial(x, r, w, who, 5, [(0.1, 0.5)])[0]
    rho = 0.5 * np.mean([w[who == i].sum() / w.sum() for i in range(4)])
    e = r - np.einsum("nd,nd->n", x, beta + b[who])
    np.testing.assert_allclose(x.T @ (w * e) / w.sum(), 0.1 * beta, atol=1e-10)
    for i in range(4):
        m = who == i
        np.testing.assert_allclose(x[m].T @ (w[m] * e[m]) / w.sum(), rho * b[i], atol=1e-10)
    assert (b[4] == 0).all()  # a stock without rows forecasts with the common part


def fake_panel(cfg, ds, mutate=None):
    rng = np.random.default_rng(3)
    A = 6
    raw = rng.normal(size=(A, N, 21)) * 0.02
    y = 0.02 * (raw[:, :, 5] / 0.02 * 0.4 + rng.normal(size=(A, N)))
    rank = np.tile(np.arange(A, dtype=float)[:, None], (1, N))
    rank[:, :150] = np.inf
    rank[5] = np.inf
    unseen = np.zeros((A, N), bool)
    unseen[5, 150:] = True
    if mutate is not None:
        y[:, mutate - 1:] = 9.0
    names = [f"ret_lag{k}" for k in range(5)] + ["ret_5d", "ret_20d", "vol_5d", "vol_20d"] + [f"c{k}" for k in range(12)]
    p = panel.Panel([panel.SAMSUNG, *"BCDEF"], raw, raw[:, :, 0], {1: y}, rank, unseen, names)
    return panel.Work(p, ds, 5, cfg), y


def test_panel_splits_every_stock_on_the_same_day_and_reads_no_future(cfg, ds):
    a, b = fake_panel(cfg, ds), fake_panel(cfg, ds, mutate=1000)
    ra, rb = (panel.run(w, y, 1, cfg)[0] for w, y in (a, b))
    for name in ra:
        np.testing.assert_array_equal(ra[name]["served"][:, :1000], rb[name]["served"][:, :1000], err_msg=name)
    served, level = ra["P0-B"]["served"], panel.levels(a[1], 1, cfg)
    y, at = a[1], slice(900, N)
    assert ((y - served)[5, at] ** 2).sum() < ((y - level)[5, at] ** 2).sum()  # a stock that was never trained on
    assert ra["P0-S"]["stocks"] == 1 and ra["P0-A"]["stocks"] == 5
    assert ra["P0-M"]["rows"] == ra["P0-S"]["rows"]


def test_new_stock_gets_the_zero_return(cfg):
    y = np.random.default_rng(0).normal(1, 1, (2, N))
    y[1, :900] = np.nan
    m = panel.levels(y, 1, cfg)
    assert (m[1, 1000:1100] == 0).all() and m[0, 1000] == pytest.approx(y[0, :999].mean())


def test_same_days_for_every_model():
    y, k = np.zeros((2, 10)), np.ones((2, 10))
    mu = np.where(np.arange(10) > 3, 1.0, np.nan) * k
    e, b = panel.date_losses(y, mu, 2 * k, k, np.ones((2, 10), bool))
    assert len(e) == len(b) == 6 and e[0] == 1 and b[0] == 4


def test_samsung_is_no_member_before_the_universe_exists(tmp_path, cfg):
    n = 600
    days = pd.bdate_range("2000-01-03", periods=n)
    own = []
    for s in (panel.SAMSUNG, "000001"):
        d = pd.DataFrame({"symbol": s, "trade_date": days, "kr_005930_close__ret": 0.01, "kr_005930_close__ret__mask": 0.0,
                          "kr_005930_close__age": 0.0, "y_h1": 0.0})
        own.append(d)
    pd.concat(own).to_parquet(tmp_path / "own.parquet")
    pd.DataFrame({"year": 2001, "symbol": [panel.SAMSUNG, "000001"], "rank": [1, 2], "rank_train": [0.0, 1.0]}).to_parquet(
        tmp_path / "ranks.parquet")
    frame = pd.DataFrame({"index_sox_close__ret": np.zeros(n), "index_kospi_close__ret": np.zeros(n), "y_h1": np.zeros(n)})
    ctx = SimpleNamespace(dates=days, horizons=[1], frame=frame)
    ds = SimpleNamespace(inp=SimpleNamespace(lookback=120), miss5=np.zeros((n, 3)), age=np.zeros((n, 3)),
                         at={"samsung": 0, "sox": 1, "kospi": 2})
    p = panel.load(ctx, ds, 50, tmp_path)
    first = int(np.flatnonzero(days.year == 2001)[0])
    assert np.isinf(p.rank[0, :first]).all() and p.rank[0, first] == 0


def test_huber_loss_resists_outliers(ds, cfg):
    u = ds.stage(800)[1]
    x = u[:, ds.at["nvda"], 1] * u[:, ds.at["usd_krw"], 1]
    rng = np.random.default_rng(5)
    clean = 0.01 * (x / x.std() + rng.standard_normal(N))
    y = np.where(rng.random(N) < 0.03, 0.4 * np.sign(rng.standard_normal(N)), clean)[None]
    sr, zero = core.Series(1, ["o"], y), np.zeros((1, N))
    err = {k: np.nanmean((single.walk("H2", sr, zero, ds, cfg, loss=k)[0][-2, 0, 900:] - 0.01 * (x / x.std())[900:]) ** 2)
           for k in ("mse", "huber")}
    assert err["huber"] < err["mse"]


def test_panel_spline_mains_read_no_future(cfg, ds):
    a, b = fake_panel(cfg, ds), fake_panel(cfg, ds, mutate=1000)
    ra, rb = (panel.run(w, y, 1, cfg, mains=True)[0] for w, y in (a, b))
    assert list(ra) == ["P0-B", "P0-N", "P1-H3"]
    for name in ra:
        assert np.isfinite(ra[name]["d"][:, 1000:1100]).all()
        np.testing.assert_array_equal(ra[name]["served"][:, :1000], rb[name]["served"][:, :1000], err_msg=name)


def test_heredity_drops_a_pair_without_mains(planted, ds, cfg):
    sr, zero = planted[0], np.zeros((2, N))
    free, held = (single.walk(k, sr, zero, ds, cfg)[0][5, 0, 900:] for k in ("H2", "H2-hered"))
    assert np.std(held) < 0.7 * np.std(free)  # a pure interaction has no mains, so the rule removes it


def test_eight_window_basis_has_eight_columns_a_pair(ds):
    x, names, groups = ds.get("diag:8", 800)
    assert x.shape == (N, 160) and len(names) == len(groups) == 160


# ---------------------------------------------------------------- checks added after the review


@pytest.mark.parametrize("h", [1, 5])
def test_forecasts_of_a_block_do_not_read_labels_that_end_in_it(planted, ds, cfg, h):
    sr, v = planted[0], 1000
    y = sr.y.copy()
    y[:, v - h:] = 5.0  # the label of day v - h ends on day v
    done = []
    for q in (sr.y, y):
        s = core.Series(h, sr.keys, q)
        low = single.run_stage("H0", s, None, ds, cfg)[0]
        done.append((low, single.run_stage("H2", s, low, ds, cfg)[0]))
    for a, b in zip(*done, strict=True):
        np.testing.assert_array_equal(a.served[:, v:v + 100], b.served[:, v:v + 100])


def test_choice_of_the_setting_does_not_read_the_calibration_days(planted, ds, cfg):
    sr, v, h = planted[0], 1200, 5
    back, k = cfg["selection"]["calibration_blocks"] * 100, core.starts(cfg, N).index(v)
    y = sr.y.copy()
    y[:, v - back - h: v] *= -3  # labels that end after the selection days
    a, b = (single.run_stage("H0", core.Series(h, sr.keys, q), None, ds, cfg)[0] for q in (sr.y, y))
    np.testing.assert_array_equal(a.choice[:, k], b.choice[:, k])


def test_panel_block_does_not_read_later_labels_prices_or_ranks(cfg, ds):
    v, h = 1000, 5
    a, y = fake_panel(cfg, ds)
    b, y2 = fake_panel(cfg, ds)
    y2[:, v - h:] = 9.0
    ra, rb = panel.run(a, y, h, cfg)[0], panel.run(b, y2, h, cfg)[0]
    for name in ra:
        np.testing.assert_array_equal(ra[name]["served"][:, v:v + 100], rb[name]["served"][:, v:v + 100], err_msg=name)
    c, y3 = fake_panel(cfg, ds)
    p = c.p
    p.raw[:, v:] *= 50
    p.ret_sd_obs[:, v:] = 3.0
    p.rank[:, v:] = p.rank[::-1, v:]
    rc = panel.run(panel.Work(p, ds, 5, cfg), y3, h, cfg)[0]
    for name in ra:
        np.testing.assert_array_equal(ra[name]["served"][:, :v], rc[name]["served"][:, :v], err_msg=name)


def test_scale_of_the_panel_ignores_stocks_that_enter_later(cfg, ds):
    a, _ = fake_panel(cfg, ds)
    b, _ = fake_panel(cfg, ds)
    for w, k in ((a, 1.0), (b, 40.0)):
        w.p.rank[4, :1100] = np.inf  # enters on day 1100
        w.p.ret_sd_obs[4] *= k
        w.p.ret_sd_obs[3, :900] = np.nan  # too short: gets the common scale
    za, zb = (panel.Work(w.p, ds, 5, cfg).z(1000) for w in (a, b))
    np.testing.assert_array_equal(za[:4], zb[:4])


def test_delisting_loss_is_kept_in_the_label():
    ret = np.array([0.0, 0.01, -0.02, -0.5, np.nan, np.nan, np.nan, np.nan])
    y = np.full(8, np.nan)
    y[0] = -0.01
    got = panel.fill_to_last_trade(y, ret, 2)
    assert got[0] == -0.01 and got[2] == pytest.approx(-0.5) and np.isnan(got[[1, 3, 4]]).tolist() == [True, True, True]
    np.testing.assert_array_equal(panel.fill_to_last_trade(y[:4], ret[:4], 2), y[:4])  # still traded on the last day


def test_eta_grid_turns_a_useless_correction_off():
    rng = np.random.default_rng(0)
    d = rng.normal(size=600)
    assert np.isinf(core.grid_eta(-d + rng.normal(size=600), d, 1, 100, [0.1, 0.3, 1.0]))
    assert np.isfinite(core.grid_eta(d + 0.1 * rng.normal(size=600), d, 1, 100, [0.1, 0.3, 1.0]))


def test_shifted_inputs_leave_the_training_rows_alone(ds):
    other = ds.shifted("nvda", 900, 0.1)
    for name in ("spline:4", "pair:20", "linear"):
        a, b = ds.get(name, 900)[0], other.get(name, 900)[0]
        np.testing.assert_array_equal(a[:900], b[:900], err_msg=name)
        assert (name == "linear") == np.array_equal(a[900:], b[900:])
    assert not np.array_equal(ds.get("linear", 900)[0][900:], ds.shifted("samsung", 900, 0.1).get("linear", 900)[0][900:])


def test_daily_ledger_file_adds_up_to_the_forecast(planted, ds, cfg, tmp_path):
    from src.tchin.hr import audit
    sr, res = core.Series(1, ["pair"], planted[0].y[:1]), {}
    for name in ("H0", "H1", "H2", "H3"):
        low = single.BASE[name]
        st, _, level = single.run_stage(name, sr, res[1, low][0] if low else None, ds, cfg)
        res[1, name] = (st, low)
    res[1, "level"] = (level, None)
    fit = audit.fits(res, {k: k for k in ("H0", "H1", "H2", "H3")}, {1: sr}, ds, cfg)
    assert audit.daily_ledger(fit, res, ds, N, 100, tmp_path / "l.parquet") < 1e-8
    shift = audit.residual_shift(fit, res, {k: k for k in ("H0", "H1", "H2", "H3")}, {1: sr}, ds, cfg)
    assert {"oof_sd", "refit_sd", "warmup_share"} <= set(shift)
    move = audit.perturbation(fit, res, ds, cfg, N, {}, {}).set_index(["stage", "group"])["mean_abs_bp"]
    assert move["H2", "nvda"] > 5 * move["H2", "gold"]


def test_picks_use_only_scores_of_the_day_and_the_buffer_saves_trades():
    from src.tchin.hr import pick
    rng = np.random.default_rng(0)
    s, member = rng.normal(size=(60, 20)), np.ones((60, 20), bool)
    s[10, 3] = np.nan
    late = s.copy()
    late[40:] = rng.normal(size=(20, 20))
    for f in (lambda a: pick.top(a, 5), lambda a: pick.buffered(a, member, 5, 2)):
        np.testing.assert_array_equal(f(s)[:40], f(late)[:40])
    a = pick.top(s, 5)
    assert np.allclose(a.sum(1), 1) and ((a > 0).sum(1) == 5).all() and a[10, 3] == 0
    b = pd.DataFrame(pick.buffered(s, member, 5, 2)).ffill().to_numpy()
    assert ((b > 0).sum(1) == 5).all()
    assert np.abs(np.diff(b, axis=0)).sum() < np.abs(np.diff(a, axis=0)).sum()
    best = np.argsort(-s, axis=1)[:, :10]
    assert all(np.isin(np.flatnonzero(b[t]), best[t]).all() for t in range(60) if t != 10)


def test_buffer_keeps_a_halted_member_and_drops_one_that_left():
    from src.tchin.hr import pick
    s = np.tile(np.arange(6.0), (4, 1))
    member = np.ones((4, 6), bool)
    s[1, 5] = np.nan  # halted for a day
    s[2:, 4], member[2:, 4] = np.nan, False  # out of the universe
    w = pd.DataFrame(pick.buffered(s, member, 2, 2)).ffill().to_numpy()
    assert [set(np.flatnonzero(x)) for x in w] == [{5, 4}, {5, 4}, {5, 3}, {5, 3}]


def test_delisting_bound_takes_the_whole_position():
    from src.tchin.evaluation import portfolio as pf
    from src.tchin.hr import pick
    d = pd.bdate_range("2020-01-01", periods=6)
    close = pd.DataFrame({"a": [1.0] * 6, "b": [1.0, 1, 1, np.nan, np.nan, np.nan]}, index=d)
    m = pf.make_market(close, close)
    target = np.full((6, 2), 0.5)
    target[1:] = np.nan
    assert pf.simulate(m, target, 1)["equity"][-1] == pytest.approx(1)
    assert pf.simulate(pick.lose_at_delisting(m, ["b"]), target, 1)["equity"][-1] == pytest.approx(0.5)


def test_equal_weight_waits_for_the_first_day_with_prices():
    from src.tchin.hr import pick

    live = np.array([[1, 1, 0], [0, 0, 0], [0, 1, 1], [1, 1, 1]], bool)
    w = pick.yearly(live, np.array([2021, 2022, 2022, 2022]))
    assert np.allclose(w[0], [0.5, 0.5, 0]) and np.allclose(w[2], [0, 0.5, 0.5])
    assert np.isnan(w[[1, 3]]).all()  # the hole trades nothing and the year is renewed once


def test_band_trades_only_beyond_the_cost_and_uses_no_later_forecast():
    from src.tchin.hr import band

    mu = np.array([0.002, 0.004, 0.001, -0.002, np.nan, -0.004, 0.0, 0.0031])
    assert band.positions(mu, 0.003).tolist() == [0, 1, 1, 1, 1, 0, 0, 1]
    assert band.positions(mu, 0.003, held=True).tolist() == [1, 1, 1, 1, 1, 0, 0, 1]
    assert band.positions(mu, 0.0).tolist() == [1, 1, 1, 0, 0, 0, 0, 1]
    later = mu.copy()
    later[5:] = 1.0
    assert (band.positions(later, 0.003)[:5] == band.positions(mu, 0.003)[:5]).all()


def test_band_cost_is_paid_once_per_change_of_position():
    from src.tchin.hr import band

    days = pd.bdate_range("2020-01-01", periods=8)
    m = band.market(pd.DataFrame({"open": 100.0, "close": 100.0}, index=days))
    end = band.run(m, np.array([0, 1, 1, 0, 0, 0, 0, 0.0]), 0.01)["equity"][-1]
    assert np.isclose(end, 0.99 * 0.99, atol=2e-4)  # bought once, sold once
