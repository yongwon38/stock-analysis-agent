"""Panel fit: equals the single-stock fit for one stock, uses the past only, keeps unseen stocks unseen.

# REQ: SPEC-§7-01, SPEC-§7-04, SPEC-§7-05, SPEC-§1.2-06, SPEC-§8.1-02, SPEC-§9-09
"""
import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch

from src.tchin.model.interactions import CoreConfig
from src.tchin.model.temporal_basis import GroupLayout, TemporalBasis
from src.tchin.models.baselines.base import prepare_X
from src.tchin.train.fit import fit_tchin
from src.tchin.train.fit_panel import fit_panel, make_store
from src.tchin.train.run_p0 import _row_nll, panel_metrics
from tests.test_basis import toy
from tests.test_parity import LOOKBACK
from src.tchin.evaluation.calibration import Dist

CPU = torch.device("cpu")
DAYS = pd.bdate_range("2010-01-04", periods=700)
FIT, SEARCH = 450, 560   # days before FIT are fitted, FIT..SEARCH scored, the rest forecast
LAYOUT = GroupLayout(("a", "b", "c"), np.array([0, 0, 1, 2]), np.array([True, False, True, True]), (1, 2),
                     {i: frozenset({i}) for i in range(3)})
KW = {"lookback": 20, "q": 8, "rank": 3, "lr": 3e-3, "batch_size": 64, "val_every": 10, "patience": 10, "max_steps": 60}
SYMBOLS = {"000001": 0, "000002": 100, "005930": 0, "000009": 0}  # symbol -> first day; 000009 is the holdout


def store(seed=0):
    rng = np.random.default_rng(seed)
    market = np.random.default_rng(99).standard_normal((len(DAYS), 2))
    parts, ranks = [], []
    for i, (s, first) in enumerate(SYMBOLS.items()):
        n = len(DAYS) - first
        x = rng.standard_normal(n) * (i + 1)
        x[rng.random(n) < 0.05] = np.nan
        y = np.nan_to_num(x)[:, None] * [0.5, 0.2] + rng.standard_normal((n, 2)) * (i + 1)
        parts.append(pd.DataFrame({"trade_date": DAYS[first:], "symbol": s, "v": x, "v__mask": np.isnan(x).astype(float),
                                   "y_h1": y[:, 0], "y_h5": y[:, 1]}))
        for year in (2011, 2012):
            ranks.append((year, s, i + 1, {"005930": 0, "000009": np.nan}.get(s, i + 2)))
    assets = {s: {"sector": i % 2, "holdout": s == "000009"} for i, s in enumerate(SYMBOLS)}
    return make_store(pd.concat(parts), pd.DataFrame(ranks, columns=["year", "symbol", "rank", "rank_train"]), assets,
                      2, ["v", "v__mask"], DAYS, (1, 5)), market


def masks():
    d = np.arange(len(DAYS))
    fit = np.column_stack([d + h < FIT for h in (1, 5)])
    val = np.column_stack([(d >= FIT) & (d + h < SEARCH) for h in (1, 5)])
    return fit, val


def run(s, market, refit=False, **kw):
    fit, val = masks()
    end = len(DAYS) if refit else SEARCH
    return fit_panel(s, market, np.zeros(market.shape, bool), LAYOUT, fit, None if refit else val, FIT, end,
                     {**KW, "panel_n": 3, **kw}, CPU)


@pytest.mark.parametrize("kw", [{"pairs": False}, {"gate": "signed", "q": 4}])
def test_one_stock_is_the_single_stock_fit(kw):
    s, market = store()
    a, b = s.start[s.target], s.start[s.target + 1]
    own = s.own.iloc[a:b].reset_index(drop=True)
    X = np.hstack([prepare_X(own, own.index[:FIT], list(own.columns)).to_numpy(np.float32), market.astype(np.float32)])
    miss = np.hstack([own.isna().to_numpy(), np.zeros(market.shape, bool)])
    fit, val = masks()
    y = s.y[a:b]
    one = fit_tchin(X[:SEARCH], miss[:SEARCH], np.arange(FIT), np.where(fit, y, np.nan)[:SEARCH],
                    np.where(val, y, np.nan)[:SEARCH], LAYOUT, {**KW, **kw}, CPU)
    many = run(s, market, panel_n=1, **kw)
    assert one.best_step == many.best_step and max(one.best_step) > 0
    loc, scale, df = one.forecast()
    got = many.forecast(np.arange(len(many.row)))
    days = s.day[many.row]
    np.testing.assert_allclose(got[0], loc[days], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(got[1], scale[days], rtol=1e-3)
    np.testing.assert_allclose(got[2], df, rtol=1e-4)


def test_the_future_and_the_holdout_never_reach_the_fit():
    s, market = store()
    kw = {"refit": True, "asset_dim": 4, "gate": "signed"}
    base = run(s, market, **kw)
    own, y, market2 = s.own.copy(), s.y.copy(), market.copy()
    late = s.day >= FIT
    own.loc[late, "v"], y[late], market2[FIT:] = 7.0, 9.0, 3.0
    hold = s.stock == s.symbols.index("000009")
    own.loc[hold, "v"] = -5.0  # even its past inputs
    other = run(dataclasses.replace(s, own=own, y=y), market2, **kw)
    for (n, p), q in zip(base.model.named_parameters(), other.model.parameters(), strict=True):
        assert torch.equal(p, q), n
    np.testing.assert_array_equal(base.y_mean, other.y_mean)


def test_forecast_rows_groups_and_membership():
    s, market = store()
    f = run(s, market, refit=True, asset_dim=4)
    stock, day = s.stock[f.row], s.day[f.row]
    sym = np.array(s.symbols)[stock]
    assert set(sym[day >= FIT]) == set(SYMBOLS)
    assert (f.asset.numpy()[sym == "000009"] == -1).all() and (f.asset.numpy()[sym != "000009"] >= 0).all()
    assert day[sym == "000009"].min() >= FIT                       # the holdout has forecast rows only
    assert day[sym == "000001"].min() == list(DAYS.year).index(2011)  # no rank in 2010
    assert day[sym == "005930"].min() == KW["lookback"] - 1        # the target is always in
    assert day[sym == "000002"].min() >= 100 + KW["lookback"] - 1  # full windows of its own
    assert set(np.array(s.symbols)[s.stock[run(s, market, panel_n=2).row]]) == {"000001", "005930"}
    loc, scale, _ = f.forecast(np.arange(len(f.row)))
    assert np.isfinite(loc).all() and (scale > 0).all()


def test_ledger_with_the_asset_term_and_an_unseen_asset():
    X, miss, layout = toy()
    basis, z = TemporalBasis.fit(X, miss, torch.arange(300), layout, LOOKBACK, 8)
    cfg = CoreConfig(rank=3, gate="signed", asset_dim=4)
    from src.tchin.model.interactions import TCHIN

    torch.manual_seed(0)
    model = TCHIN(basis, 3, cfg, n_assets=2, n_sectors=2).double()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.3)
    rows, ref = z[300:304], z[29:300]
    who = (torch.tensor([0, 1, -1, -1]), torch.tensor([0, 0, 0, 1]))
    dist, terms = model(rows, ref, asset=who), model.terms(rows, ref, asset=who)
    t = terms["mu"]
    parts = [t.main, t.asset, *t.inter.values(), *t.context.values()]
    assert torch.allclose(t.bias + sum(p.sum(1) for p in parts), dist.loc)
    e = model.asset.embed(*who)
    assert torch.equal(e[2], model.asset.sector[0]) and torch.equal(e[3], model.asset.sector[1])
    assert torch.allclose(e[0] - e[2], model.asset.asset[0])


def test_forecasts_without_a_label_are_saved():
    from types import SimpleNamespace

    from src.tchin.train.run_p0 import _panel_rows

    s, _ = store()
    n = 3
    o = {"stock": np.array([0, 1, 2]), "day": np.array([600, 600, 10]), "y": np.array([[np.nan], [0.1], [0.1]]),
         "trained": np.ones(n, bool), **{k: np.ones((n, 1)) for k in ("loc", "scale", "bench_loc", "bench_scale")},
         "bench_df": np.ones(1)}
    ctx = SimpleNamespace(horizons=(1,), panel=s, dates=DAYS)
    out = _panel_rows(ctx, "m", 1, SimpleNamespace(fold_id=0), {"others": o, "df": np.ones(1)}, np.arange(len(DAYS)) > 500)
    assert list(out["symbol"]) == ["000001", "000002"] and np.isnan(out["y"].iloc[0])


def test_panel_metrics_compare_with_the_stock_own_benchmark():
    n = 300
    y = np.random.default_rng(0).standard_normal(n)
    r = pd.DataFrame({"model": "m", "horizon": 1, "fold": 0, "date": np.repeat(DAYS[:150], 2), "symbol": ["A", "B"] * 150,
                      "group": "trained", "y": y, "loc": 0.9 * y, "scale": 0.3, "df": 5.0, "bench_loc": 0.0,
                      "bench_scale": 1.0, "bench_df": 5.0})
    r = pd.concat([r, r.iloc[:3].assign(y=np.nan)], ignore_index=True)  # forecasts without a label are kept, not scored
    m = panel_metrics(r).iloc[0]
    assert m["n_days"] == 150 and m["n_stocks"] == 2 and m["direction_acc"] == 1 and m["nll_diff_hi"] < 0
    assert m["r2_oos"] == pytest.approx(0.99)
    assert m["nll"] == pytest.approx(_row_nll(y, Dist("t", 0.9 * y, np.full(n, 0.3), np.full(n, 5.0))).mean())
