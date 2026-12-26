"""Layered volatility: no future day changes a forecast, the fit is the minimum of its loss, the gates stop at the first failure."""
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize

from src.tchin.rb import panel_volatility as V

C = yaml.safe_load(V.CONFIG.read_text(encoding="utf-8"))


def test_target_uses_only_the_next_h_returns():
    r = np.arange(6.0)
    np.testing.assert_allclose(V.ahead(r, 3)[:4], [1, 2, 3, 4])
    assert np.isnan(V.ahead(r, 3)[4:]).all()


def test_garch_forecasts_do_not_see_later_returns():
    rng = np.random.default_rng(0)
    x = rng.standard_t(5, 1500) * 0.02
    a = V.garch(x, np.arange(1500), 1200, 1450, [1, 5, 20], 3)
    y = x.copy()
    y[1300:] *= 5
    b = V.garch(y, np.arange(1500), 1200, 1450, [1, 5, 20], 3)
    for h in (1, 5, 20):
        np.testing.assert_allclose(a["GARCH-t"][h][:1300], b["GARCH-t"][h][:1300])
        for k in ("GJR-t", "EGARCH-t"):
            assert len(a[k][h]) == 250
            np.testing.assert_allclose(a[k][h][:100], b[k][h][:100])
    assert not np.allclose(a["GARCH-t"][5][1301:], b["GARCH-t"][5][1301:])
    assert 0.3 < np.mean(a["EGARCH-t"][20]) / np.mean(x ** 2) < 3


def test_fit_is_the_minimum_with_and_without_stock_deviations():
    rng = np.random.default_rng(1)
    n, stock = 900, np.repeat([0, 1, 2], 300)
    z, base = np.column_stack([np.ones(n), rng.standard_normal((n, 3))]), rng.standard_normal(n) * 0.3
    y = np.exp(base + z @ [0.2, 0.4, 0, -0.1] + 0.3 * (stock == 1) * z[:, 1]) * rng.chisquare(3, n) / 3

    def loss(q, dev):
        b, d = q[:4], q[4:].reshape(-1, 2)
        eta = base + z @ b + ((z[:, :2] * d[stock]).sum(1) if len(d) else 0)
        return np.mean(y * np.exp(-eta) + eta) + 0.05 * (b[1:] ** 2).sum() + dev / 6 * (d ** 2).sum()

    b, d = V.fit(z, base, y, 0.1)
    np.testing.assert_allclose(b, minimize(loss, np.zeros(4), (0.0,), tol=1e-12).x, atol=1e-4)
    b, d = V.fit(z, base, y, 0.1, stock, 2, 0.5)
    np.testing.assert_allclose(np.r_[b, d.ravel()], minimize(loss, np.zeros(10), (0.5,), tol=1e-12).x, atol=1e-4)


def test_broken_high_low_is_missing():
    days = pd.date_range("2020-01-01", periods=3)
    px = pd.DataFrame({"trade_date": days, "open": [10, 10, 10], "close": [11, 11, 11], "high": [12, 10.5, 12], "low": [9, 9, 9], "volume": [1, 1, 0]})
    assert np.isfinite(V.high_low(px, days)).tolist() == [True, False, False]


def made(sizes: dict) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    day = np.repeat(np.arange(600), 3)
    y = rng.chisquare(5, len(day)) / 5
    t = pd.DataFrame({"h": 5, "symbol": np.tile(["005930", "a", "b"], 600), "day": day, "y": y})
    e = rng.choice([-1.0, 1.0], len(day))
    return t.assign(**{m: sizes[m] * e for m in V.MODELS})


def test_gates_stop_at_the_first_failure():
    same = {"GARCH-t": 0.6, "GJR-t": 0.6, "EGARCH-t": 0.6, "V0": 0.6}
    got = V.judge(made(same | {"V1": 0.3, "V2": 0.4, "V3": 0.0, "V4": 0.0}), C)
    assert got["adopted"] == "V1" and got["V2"]["tested"] and not got["V3"]["tested"]
    assert V.judge(made(same | {"V1": 0.3, "V2": 0.2, "V3": 0.1, "V4": 0.0}), C)["adopted"] == "V4"
    assert V.judge(made(same | {"V1": 0.6, "V2": 0.0, "V3": 0.0, "V4": 0.0}), C)["adopted"] is None


def test_inputs_do_not_change_when_later_days_change():
    from types import SimpleNamespace

    rng = np.random.default_rng(4)
    r, hl, sox, vix = rng.standard_normal((3, 80)) * 0.02, rng.random((3, 80)) * 1e-3, rng.standard_normal(80) * 0.02, 20 + rng.random(80)
    member, p = np.ones((3, 80), bool), SimpleNamespace()
    kit = lambda s, v: SimpleNamespace(raw={"sox": s, "vix_level": v})  # noqa: E731
    cut = lambda a: np.where(np.arange(80) > 50, a * 9, a)  # noqa: E731
    a = V.terms(None, p, member, hl, r, kit(sox, vix))
    b = V.terms(None, p, member, cut(hl), cut(r), kit(cut(sox), cut(vix)))
    for k in a:
        np.testing.assert_allclose(a[k][:, :51], b[k][:, :51])
        assert not np.allclose(a[k][:, 51:], b[k][:, 51:])
