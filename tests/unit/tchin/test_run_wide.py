from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.tchin.gl import run_wide as rw
from src.tchin.gl import sense as se
from src.tchin.gl.run_recency import day_weights


def small(seed=0, n=900, S=8):
    """A tiny stand-in for run_fd.Setup: every stock on every day, two base columns and one with the extra penalty."""
    rng = np.random.default_rng(seed)
    day, stock = np.tile(np.arange(n), S), np.repeat(np.arange(S), n)
    x = rng.normal(size=(n * S, 3)).astype(np.float32)
    z = 0.5 * x[:, [0]] + rng.normal(size=(n * S, 1))
    base = {"window": {"first_test": 700, "step": 100, "search": 150}, "models": {"lgbm": dict(learning_rate=0.1, num_leaves=7, min_child_samples=20)}}
    c = {"ridge": {"alphas": [0.01, 1.0], "extra": [0.1, 1.0]}, "loss": {"variances": {"fold": 4, "alpha": 1.0}}}
    u = SimpleNamespace(d=SimpleNamespace(dates=np.arange(n)), base=base, c=c, hs=[5], rule={"lgbm": {"trees": [10, 20]}, "seed": 0}, day=day, member=stock > 0,
                        inp=SimpleNamespace(x=x, row=np.arange(n * S)), pick=lambda m: (np.array([0, 1]), np.array([2]) if m == "B" else np.zeros(0, int)))
    return u, z


CPU = torch.device("cpu")


@pytest.mark.parametrize("run", [{"days": "all"}, {"last": 300}])
def test_later_labels_and_inputs_and_the_target_stock_do_not_change_a_forecast(run):
    u, z = small()
    a = rw.window(u, 0, z, run, CPU)[0]
    z2 = np.where((u.day[:, None] + 5 >= 700) | ~u.member[:, None], 9.0, z)
    u.inp.x = np.where(u.day[:, None] >= 800, 5.0, u.inp.x).astype(np.float32)
    b = rw.window(u, 0, z2, run, CPU)[0]
    for m in ("B", "B_lgbm"):
        np.testing.assert_array_equal(a[m], b[m])
        assert np.corrcoef(a[m][:, 0], u.inp.x[a["at"], 0])[0, 1] > 0.8


def test_days_before_the_last_n_are_dropped():
    u, z = small()
    old = u.day < 100                    # the last 300 days before day 550 start on day 250
    a, b = (rw.window(u, 0, q, {"last": 300}, CPU)[0] for q in (z, np.where(old[:, None], -z, z)))
    np.testing.assert_array_equal(a["B_lgbm"], b["B_lgbm"])
    assert u.time_weight is None


def test_a_run_without_dropped_days_is_the_full_run():
    assert rw.same_as_all({"days": "all"}, 9999) and rw.same_as_all({"last": 2500}, 2500) and not rw.same_as_all({"last": 2500}, 2501)
    assert day_weights(3000, {"last": 2500})(2500)[:2500].all() and not day_weights(3000, {"last": 2500})(2501)[:2501].all()


def test_scaling_in_blocks_changes_nothing():
    x = torch.randn(500, 7)
    x[::9, 2] = torch.nan
    fit = torch.arange(500) < 300
    torch.testing.assert_close(se.scaled(x, fit), se.scaled(x, fit, large=10, block=3))


def test_scored_rows_must_all_be_there_with_the_same_label():
    def one(symbols, keep):
        stock = np.repeat(np.arange(len(symbols)), 4)
        s = SimpleNamespace(symbols=symbols, stock=stock)
        zu = np.array([[ord(symbols[i]) + d] for i in range(len(symbols)) for d in range(4)], float)
        return SimpleNamespace(d=SimpleNamespace(store=s), day=np.tile(np.arange(4), len(symbols)), inp=SimpleNamespace(row=np.arange(len(stock))), zu=zu), np.flatnonzero(np.isin(stock, keep))

    (u, at), (v, bt) = one(["a", "b", "c"], [0, 1, 2]), one(["c", "a"], [0, 1])
    np.testing.assert_array_equal(rw.on_rows(u, at, u.zu[at], v, bt), v.zu[bt])
    with pytest.raises(ValueError):
        rw.on_rows(u, at[:8], u.zu[at[:8]], v, bt)
    v.zu = v.zu + 1
    with pytest.raises(AssertionError):
        rw.on_rows(u, at, u.zu[at], v, bt)


def test_target_and_size_of_the_wide_universe():
    b = rw.wide_base({"panel": {"name": "p", "size": 300}}, {"universe": {"size": 100, "min_history": 120}, "exclude": ["005930"]})
    assert b["universe"] == {"size": 300, "min_history": 120} and b["exclude"] == ["005930"] and b["clean"] == "data/clean/p"
    r = pd.DataFrame({"year": 2001, "symbol": ["005930", *(f"s{i}" for i in range(400))], "rank": range(1, 402)})
    q = rw.fu.true_ranks(r, 300)
    assert len(q) == 300 and (q["rank_train"] > 0).sum() == 299 and q["rank_train"].max() == 300
