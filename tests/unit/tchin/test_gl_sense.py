"""DS-GL-CHIN inputs, ridge with two penalties, gates."""
# REQ: SPEC-§1.2-02, SPEC-§1.2-06, SPEC-§8.1-02
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.tchin.gl import run_ds as ds
from src.tchin.gl import sense as se

C = yaml.safe_load(open("configs/ds_gl_chin.yaml", encoding="utf-8"))
OWN = [f"{se.P}{k}" for k in ("_close__ret", "__log_co", "_high__ret", "_low__ret", "_volume__dvol")]
SERIES = [*C["inputs"]["macro"].values(), *C["inputs"]["level"].values(), *C["inputs"]["index"].values()]


def make(n=400, stocks=4, seed=0):
    rng = np.random.default_rng(seed)
    first = [0, 0, 50, 0][:stocks]
    day = np.concatenate([np.arange(f, n) for f in first])
    start = np.append(0, np.cumsum([n - f for f in first]))
    own = pd.DataFrame(rng.normal(0, 0.02, (len(day), 5)), columns=OWN)
    own[f"{se.P}_close__ret"] = own[f"{se.P}_close__ret"].mask(rng.random(len(day)) < 0.03)
    m = pd.DataFrame(rng.normal(0, 0.01, (n, len(SERIES))), columns=SERIES).mask(rng.random((n, len(SERIES))) < 0.1)
    s = SimpleNamespace(start=start, day=day, own=own, stock=np.repeat(np.arange(stocks), np.diff(start)), target=0, symbols=list("abcd")[:stocks])
    return s, m, np.full(len(day), 0.02)


def test_correlation_and_beta_equal_pandas_and_lag_pairs_the_earlier_move():
    s, m, sd = make()
    inp = se.build(s, m, sd, np.ones(len(s.day), bool), C["inputs"])
    a, b = s.start[2], s.start[3]
    r = s.own[OWN[0]].iloc[a:b].reset_index(drop=True)
    for lag, w in ((0, 60), (1, 60), (5, 120)):
        q = m["fx_usd_krw_close__ret"].shift(lag).iloc[50:].reset_index(drop=True)
        want = r.rolling(w, min_periods=w // 2).corr(q.where(r.notna()))
        got = inp.x[a:b, inp.name.index(f"usd_krw_corr{w}_lag{lag}")]
        np.testing.assert_allclose(got[w:], want.to_numpy()[w:], atol=2e-4)
    ok = r.notna() & q.notna()
    q1 = m["fx_usd_krw_close__ret"].shift(1).iloc[50:].reset_index(drop=True)
    ok = (r.notna() & q1.notna()).to_numpy()[-60:]
    slope = np.polyfit(q1.to_numpy()[-60:][ok], r.to_numpy()[-60:][ok], 1)[0]
    assert inp.x[b - 1, inp.name.index("usd_krw_beta60_lag1")] == pytest.approx(slope, rel=1e-4)


def test_inputs_use_nothing_later_and_no_other_stock():
    s, m, sd = make()
    keep = np.ones(len(s.day), bool)
    x = se.build(s, m, sd, keep, C["inputs"]).x
    t = 300
    s2, m2, _ = make()
    s2.own.loc[s2.day > t] = 0.5
    m2.iloc[t + 1 :] = 0.5
    np.testing.assert_allclose(se.build(s2, m2, sd, keep, C["inputs"]).x[s.day <= t], x[s.day <= t], atol=1e-6)  # running sums round differently
    s3, m3, _ = make()
    s3.own.loc[s3.stock == 1] = 0.1  # another stock
    np.testing.assert_allclose(se.build(s3, m3, sd, keep, C["inputs"]).x[s.stock != 1], x[s.stock != 1], atol=1e-6)  # running sums round differently
    assert all(c.startswith(("fx_", "rate_", "index_", "commodity_")) for c in SERIES)


def test_largest_fall():
    p = np.array([0.0, 1.0, 0.4, 0.6, 0.1, 2.0, 1.9])
    np.testing.assert_allclose(se.largest_fall(p, np.array([0, 7]), 4)[3:], [0.6, 0.9, 0.5, 0.5])


def test_ridge_with_two_penalties():
    rng = np.random.default_rng(1)
    x, w = torch.as_tensor(rng.normal(size=(500, 6)), dtype=torch.float32), torch.full((500,), 1 / 500)
    y = x[:, 0] - x[:, 4] + torch.as_tensor(rng.normal(size=500), dtype=torch.float32)
    G, b, _, _ = se.gram(x, y, w)
    base, new = np.arange(3), np.array([4, 5])
    sol = {(a, k): B for a, k, B in se.solutions(G, b, base, new, [0.1], [1, 10, np.inf])}
    for k in (1, 10):
        c = [0, 1, 2, 4, 5]
        pen = torch.diag(torch.tensor([0.1] * 3 + [0.1 * k] * 2, dtype=torch.float64))
        torch.testing.assert_close(sol[0.1, k][c], torch.linalg.solve(G[c][:, c] + pen, b[c]))
    only = se.solutions(G, b, base, np.zeros(0, int), [0.1], [1, 10])
    assert len(only) == 1 and torch.equal(only[0][2], sol[0.1, np.inf]) and sol[0.1, np.inf][3:].abs().sum() == 0


def test_scaling_uses_the_training_rows_only():
    x = torch.randn(300, 3)
    fit = torch.arange(300) < 200
    a = se.scaled(x, fit)
    y = x.clone()
    y[250:] = 99.0
    assert torch.equal(se.scaled(y, fit)[:250], a[:250]) and abs(float(a[:200].mean())) < 1e-5
    y[0, 1] = torch.nan
    assert se.scaled(y, fit)[0, 1] == 0


def setup(n=700):
    s, m, sd = make(n)
    u = object.__new__(ds.Setup)
    base = {"window": {"first_test": 450, "step": 100, "search": 100}}
    u.d, u.c, u.base, u.hs = SimpleNamespace(dates=pd.bdate_range("2010-01-01", periods=n), store=s), C, base, [1, 5]
    u.inp = se.build(s, m, sd, np.ones(len(s.day), bool), C["inputs"])
    u.day, u.member = s.day[u.inp.row], s.stock[u.inp.row] != 0
    return u, np.random.default_rng(3).normal(size=(len(u.day), 2))


def test_window_never_sees_the_target_stock_or_an_unfinished_label():
    u, Z = setup()
    at, f, _ = ds.window(u, 0, Z, [1, 5], ("E2", "E4"), "cpu")
    assert u.day[at].min() == 450 and u.day[at].max() == 549
    Z2 = Z.copy()
    Z2[~u.member] = 7.0                       # the target's labels
    Z2[u.day >= 449, 0] = 7.0                 # a 1-day label of day 449 ends on 450, the first test day
    Z2[u.day >= 445, 1] = 7.0
    _, g, _ = ds.window(u, 0, Z2, [1, 5], ("E2", "E4"), "cpu")
    for m in f:
        np.testing.assert_array_equal(f[m], g[m])
    Z2[u.day == 448, 0] = 7.0
    assert not np.array_equal(ds.window(u, 0, Z2, [1, 5], ("E2",), "cpu")[1]["E2"], f["E2"])


def test_model_columns():
    u, _ = setup()
    e2, none = u.pick("E2")
    assert len(none) == 0 and not {"sense", "product"} & set(u.inp.kind[e2])
    assert set(u.inp.lag[u.pick("E3_lag0")[1]]) == {0} and set(u.inp.lag[u.pick("E3_lag1")[1]]) == {1, 3, 5}
    a, b = u.pick("E4_macro")
    assert not set(C["inputs"]["index"]) & set(u.inp.series[np.r_[a, b]])


def test_gates(tmp_path, monkeypatch):
    row = {"model": "E3", "against": "E2", "h": 5, "lo": 0.1, "first8": 0.1, "last9": 0.1}
    assert ds.gate_1(pd.DataFrame([row]), [1, 5, 20]) == ["E3 h5"]
    for bad in ({"lo": -0.1}, {"last9": -0.1}, {"h": 60}, {"model": "E3_lag0"}):
        assert ds.gate_1(pd.DataFrame([row | bad]), [1, 5, 20]) == []
    f = tmp_path / "synthetic.json"
    assert not ds.passed(f, "verdict", "passes")
    f.write_text(json.dumps({"verdict": {"passes": True}, "config_sha256": "other"}))
    assert not ds.passed(f, "verdict", "passes")
    monkeypatch.setattr(ds, "OUT", tmp_path)
    assert ds.main([]) == 1


def days_and_rows(seed=5, n=60, a=4):
    rng = np.random.default_rng(seed)
    count = rng.integers(2, 9, n)
    day = np.repeat(np.arange(n), count)
    x = rng.normal(size=(len(day), a)) + rng.normal(size=(n, a))[day]
    y = x[:, 0] + rng.normal(size=len(day)) + 2 * rng.normal(size=n)[day]
    return day, count, x, y


def test_adjusted_gram_is_generalized_least_squares():
    day, count, x, y = days_and_rows()
    own, common, n = 1.3, 0.7, len(count)
    w = (1 / count[day]) / n
    t = lambda q: torch.as_tensor(q, dtype=torch.float64)  # noqa: E731
    G, b, mx, my = se.gram(t(x), t(y), t(w), torch.as_tensor(day), se.omega(own, common, torch.as_tensor(count)))
    B = se.solutions(G, b, np.arange(4), np.zeros(0, int), [0.2], [1])[0][2].numpy()
    X, A, c = np.column_stack([np.ones(len(day)), x]), np.diag([0.0, 0.2, 0.2, 0.2, 0.2]), np.zeros(5)
    for d in range(n):                        # each day: inverse covariance, in units of the own variance, over the stocks of the day
        k = count[d]
        V = np.linalg.inv(own * np.eye(k) + common * np.ones((k, k))) * own / k / n
        A += X[day == d].T @ V @ X[day == d]
        c += X[day == d].T @ V @ y[day == d]
    want = np.linalg.solve(A, c)
    np.testing.assert_allclose(B, want[1:], atol=1e-9)
    assert float(my - mx @ torch.as_tensor(B)) == pytest.approx(want[0], abs=1e-9)
    same = se.gram(t(x), t(y), t(w), torch.as_tensor(day), se.omega(own, 0.0, torch.as_tensor(count)))
    for p, q in zip(same, se.gram(t(x), t(y), t(w)), strict=True):
        torch.testing.assert_close(p, q)


def test_variances_and_adjusted_error():
    rng = np.random.default_rng(6)
    n, k = 4000, 20
    day = torch.as_tensor(np.repeat(np.arange(n), k))
    e = torch.as_tensor(rng.normal(0, 1.5, n * k) + 0.5 * rng.normal(size=n)[day])
    own, common = se.variances(e, day, n)
    assert own == pytest.approx(2.25, rel=0.03) and common == pytest.approx(0.25, rel=0.1)
    plain, adjusted = se.day_errors(e[:, None], day, own, common)
    m = e.reshape(n, k).mean(1)
    want = ((e.reshape(n, k) - m[:, None]) ** 2).mean(1) + own / (own + k * common) * m**2
    torch.testing.assert_close(adjusted[:, 0], want)
    torch.testing.assert_close(plain[:, 0], (e.reshape(n, k) ** 2).mean(1))


def test_choice_keeps_the_plain_error_in_view():
    rng = np.random.default_rng(7)
    noise = torch.as_tensor(rng.normal(size=(250, 1)))
    small = torch.as_tensor(rng.normal(size=(250, 3))) * 0.1
    small = small - small.mean(0)
    plain = 5 + noise + small + torch.tensor([0.0, 0.001, 1.0])   # the third is clearly worse in the plain error
    adjusted = torch.tensor([3.0, 2.0, 1.0]).expand(250, 3)
    assert se.choose(plain, adjusted, 5) == 1
    flat = torch.ones(250, 3)
    assert se.choose(flat, adjusted, 5) == 2 and se.choose(torch.tensor([[1.0, 2.0, 3.0]]).expand(9, 3), adjusted[:9], 120) == 0


def test_forecast_of_a_stock_does_not_use_the_day_of_the_others():
    u, Z = setup()
    at, f, log = ds.window(u, 0, Z, [1, 5], ("E4",), "cpu")
    assert set(log["variances"]) == {"fit/0", "refit/0", "fit/1", "refit/1"}
    last = u.day == 549
    s = u.inp.x.copy()
    s[last & (u.d.store.stock[u.inp.row] == 1)] += 1.0      # another stock on the forecast day
    u.inp.x = s
    g = ds.window(u, 0, Z, [1, 5], ("E4",), "cpu")[1]
    keep = ~(last[at] & (u.d.store.stock[u.inp.row][at] == 1))
    np.testing.assert_array_equal(f["E4"][keep], g["E4"][keep])
