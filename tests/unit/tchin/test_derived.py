"""Derived variables and GL-CHIN of configs/gl_chin_derived.yaml."""
# REQ: SPEC-§9-05, PAPER-§8.2-05
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.tchin.gl import chin40 as ch
from src.tchin.gl import derived as dv
from src.tchin.gl import run_derived as rd
from src.tchin.gl.run_recency import day_weights
from src.tchin.gl.sense import P

RULE = yaml.safe_load(rd.CONFIG.read_text(encoding="utf-8"))
GIVEN = yaml.safe_load(open(RULE["given"], encoding="utf-8"))
SERIES = [*GIVEN["inputs"]["macro"], *GIVEN["inputs"]["index"]]
CPU = torch.device("cpu")


def raw(n=700, stocks=8, seed=0):
    g = np.random.default_rng(seed)
    change = pd.DataFrame(g.standard_normal((n, 12)) * 0.01, columns=SERIES)
    level = pd.DataFrame({"vix": 20 + g.standard_normal(n), "ust_10y": 3 + np.cumsum(g.standard_normal(n)) * 0.02, "ust_2y10y": 1 + np.cumsum(g.standard_normal(n)) * 0.02,
                          "usd_krw": 1100 * np.exp(np.cumsum(change["usd_krw"]))})
    day, start = np.tile(np.arange(n), stocks), np.arange(stocks + 1) * n
    r = 0.01 * g.standard_normal(n * stocks) + 0.3 * change["kospi"].to_numpy()[day]
    own = pd.DataFrame({f"{P}_close__ret": r, f"{P}__log_co": r / 2, f"{P}_high__ret": r + 0.01, f"{P}_low__ret": r - 0.01, f"{P}_volume__dvol": g.standard_normal(len(r)) * 0.2})
    return own, np.full(len(r), 0.02), start, day, change, level


def build(a):
    return dv.variables(*a, [1, 5, 20], RULE["inputs"]["days"])


def test_forty_variables_and_the_sizes_of_the_sets():
    parts, x = build(raw())
    size = {s: sum(len(parts[p]) for p in v) for s, v in RULE["sets"].items()}
    assert size == {"F0": 19, "F1": 31, "F2": 31, "F3": 37, "F4": 40}
    assert list(x[1]) == list(x[20])


def test_variables_of_a_day_ignore_later_days_and_other_stocks():
    a, cut = raw(), 500
    b = [v.copy() for v in a]
    late = a[3] > cut
    b[0].loc[late] *= -3
    b[4].iloc[cut + 1 :] *= -2
    b[5].iloc[cut + 1 :] *= 1.5
    b[0].loc[np.arange(len(late)) < 700] *= 2          # the first stock, all days
    x, y = build(a)[1], build(b)[1]
    keep = ~late & (np.arange(len(late)) >= 700)
    for h in x:
        for n in x[h]:
            np.testing.assert_allclose(x[h][n][keep], y[h][n][keep], atol=1e-7, err_msg=f"{n} {h}")


def test_yield_change_after_a_holiday_comes_from_the_level_and_a_repeat_stays_missing():
    level, change = np.array([3.0, 3.1, 3.1, 3.3, 3.2]), np.array([np.nan, 0.1, np.nan, np.nan, -0.1])
    np.testing.assert_allclose(dv.yield_changes(change, level), [np.nan, 0.1, np.nan, 0.2, -0.1])


def test_shock_uses_the_days_before_the_move():
    m = np.random.default_rng(1).standard_normal((200, 1))
    m[150:155] += 4
    past = m[90:150, 0]
    want = (m[150:155, 0].sum() - 5 * past.mean()) / (past.std(ddof=1) * np.sqrt(5))
    assert dv.shocks(m, 5, 60)[154, 0] == pytest.approx(np.clip(want, -5, 5))
    assert dv.shocks(m[:155] / 10, 5, 60)[149, 0] == pytest.approx(dv.shocks(m, 5, 60)[149, 0])


# ------------------------------------------------------------------ model


def part(n_day=300, per=6, p=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    day = torch.arange(n_day).repeat_interleave(per)
    z = torch.randn(len(day), p, generator=g)
    z[:, 0] = torch.randn(n_day, generator=g)[day]                     # one series that all stocks share
    y = 0.4 * z[:, 1] - 0.5 * z[:, 2] * z[:, 3] + torch.randn(len(day), generator=g) + torch.randn(n_day, generator=g)[day]
    w = 2.0 ** ((day - n_day).float() / 100) / per
    return z, torch.triu_indices(p, p, 1), ch.Part(y, w / w.sum(), day, torch.full((n_day,), 0.3), 5)


def test_moments_equal_the_textbook_gls():
    z, pairs, d = part(40, 4)
    G, b, m, my, _ = ch.moments(z, pairs, d)
    X = np.column_stack([np.ones(len(z)), ch.design(z, pairs).numpy()]).astype(float)
    V = np.zeros((len(z),) * 2)
    for t in range(40):
        i = np.flatnonzero(d.day.numpy() == t)
        w = d.w.numpy()[i].astype(float)
        V[np.ix_(i, i)] = np.diag(w) - 0.7 * np.outer(w, w) / w.sum()
    want = np.linalg.solve(X.T @ V @ X, X.T @ V @ d.y.numpy())
    B = np.linalg.solve(G.numpy(), b.numpy())
    np.testing.assert_allclose(B, want[1:], atol=1e-4)
    assert float(my) - m.numpy() @ B == pytest.approx(want[0], abs=1e-4)


def test_solution_meets_the_optimality_conditions_and_finds_the_pair():
    z, pairs, d = part(1500)
    G, b, _, _, noise = ch.moments(z, pairs, d)
    B, _ = ch.solve(G, b, noise, 5, [0.01, 1.0], [1.0, 0.5])
    assert not B[5:, :, 0].any()                                       # the first penalty keeps no pair
    kept = torch.nonzero(B[5:, 0, 1])[:, 0].tolist()
    assert (pairs[:, kept].T == torch.tensor([2, 3])).all(1).any()
    r, c = 2 * (b - G @ B[:, 0, 1]), B[:, 0, 1]
    np.testing.assert_allclose(r[:5], 2 * 0.01 * c[:5], atol=1e-8)
    size = r[5:].abs() / noise[5:]
    on = c[5:] != 0
    assert float(size[~on].max()) <= float(size[on].min()) * 1.01


def test_encoder_starts_at_the_last_value_and_finds_an_older_day():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(9000, 3, generator=g)
    fit = torch.arange(9000) >= 60
    phi = ch.paths(x, 60, 6, fit)
    np.testing.assert_allclose(phi[fit, :, 0], (x[fit] - x[fit].mean(0)) / x[fit].std(0, unbiased=False), atol=1e-4)
    later = x.clone()
    later[5000:] = 9
    s = x[fit].std(0, unbiased=False)
    assert torch.allclose(ch.paths(later, 60, 6, torch.arange(9000) == 61)[:5000].nan_to_num(), ch.paths(x, 60, 6, torch.arange(9000) == 61)[:5000].nan_to_num())
    assert (s > 0).all()
    mean = torch.nn.functional.avg_pool1d(x.T[:, None], 10, 1)[:, 0].T       # rows t .. t+9
    y = torch.zeros(9000)
    y[14:] = 3 * mean[: 9000 - 14, 1]                                       # days t-14 .. t-5
    y = y + 0.3 * x[:, 1] + 0.5 * torch.randn(9000, generator=g)
    d = ch.Part(y, fit.float() / fit.sum(), torch.arange(9000), torch.ones(9000), 1)
    W, none, err = ch.first_weights(3, 7, CPU), torch.zeros((2, 0), dtype=torch.long), []
    for _ in range(3):
        z = ch.encode(phi, W, fit)
        G, b, m, my, noise = ch.moments(z, none, d)
        B = ch.solve(G, b, noise, 3, [1e-4], [1.0])[0][:, 0, 0]
        err.append(float(((y - my - (z.double() - m) @ B)[fit] ** 2).mean()))
        W, moved = ch.improve(phi, W, z, B, none, d, fit, 0.3)
        if not err[1:]:
            assert moved == 1 and bool((W[1, 1:] != 0).any())        # the other two variables stay at their last value
    assert err[-1] < 0.75 * err[0]


def test_correction_is_zero_without_a_signal_and_finds_a_different_coefficient():
    g = np.random.default_rng(5)
    x, day = g.standard_normal((4000, 6)), np.arange(4000)
    e = g.standard_normal(4000)
    quiet, _ = ch.correction(x, e, day, np.ones(4000), 1)
    b, _ = ch.correction(x, e + 0.5 * x[:, 2], day, np.ones(4000), 1)
    assert np.abs(quiet).max() < 0.05
    assert b[3] == pytest.approx(0.5, abs=0.06)


# ------------------------------------------------------------------ one window from inputs to forecasts


def setup(a, z):
    parts, x = build(a)
    n, stocks = 700, 8
    day, stock = a[3], np.repeat(np.arange(stocks), n)
    old = np.tile(np.arange(n), stocks) >= 119
    u = SimpleNamespace(rule=RULE, c=GIVEN, hs=[1, 5, 20], base={"window": {"first_test": 600, "step": 50, "search": 100}}, d=SimpleNamespace(dates=np.arange(n)), day=day, z=z,
                        member=old & (stock > 0), samsung=old & (stock == 0), chip=old & np.isin(stock, [1, 2, 3]), parts=parts, names=list(x[1]),
                        x={h: np.column_stack(list(v.values())).astype(np.float32) for h, v in x.items()}, time=day_weights(n, {"half_life": 1250}))
    u.columns = lambda s: rd.Setup.columns(u, s)
    return u


def test_forecasts_ignore_later_labels_and_global_ignores_samsung():
    a = raw()
    rows = len(a[1])
    stock, day = np.repeat(np.arange(8), 700), a[3]
    x = build(a)[1][5]
    z = np.random.default_rng(7).standard_normal(rows) + 0.6 * np.nan_to_num(x["ret1"]) * np.nan_to_num(x["gap1"]) + 0.5 * np.nan_to_num(x["ret5"])

    def run(label):
        return rd.models(setup(a, label), rd.Problem(setup(a, label), 0, 5, label, CPU), ["F4"])

    old = run(z)
    later = np.where(day + 5 >= 600, 50.0, z)                     # labels that had not ended before the first test day
    for m, r in run(later).items():
        for s in rd.STEPS:
            np.testing.assert_array_equal(r["f"][s], old[m]["f"][s])
    other = run(np.where(stock == 0, -z, z))
    for m, r in other.items():
        np.testing.assert_array_equal(r["f"]["G"], old[m]["f"]["G"])
        np.testing.assert_array_equal(r["f"]["GS"], old[m]["f"]["GS"])
    assert not np.array_equal(other["static_F4"]["f"]["GSL"], old["static_F4"]["f"]["GSL"])
    assert set(old) == {"static_F4", "temporal_F4", "linear_F4"}
    assert old["static_F4"]["log"]["pairs"] > 0 and old["linear_F4"]["log"]["pairs"] == 0
    t = old["static_F4"]["table"]
    np.testing.assert_allclose(np.add(np.add(t["Global"], t["sector"]), t["local"]), t["final"], atol=1e-5)
    if old["temporal_F4"]["log"]["encoder_share"] == 1 and not old["temporal_F4"]["log"]["past_mean"]:
        np.testing.assert_allclose(old["temporal_F4"]["f"]["GSL"], old["static_F4"]["f"]["GSL"], atol=1e-6)
