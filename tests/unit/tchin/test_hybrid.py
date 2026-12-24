"""Hybrid: base forecasts come from earlier days only, and T-CHIN corrects the location only.

# REQ: SPEC-§7-10, SPEC-§7-11, SPEC-§7-13, PAPER-§7.1-03~05, SPEC-§1.2-02, SPEC-§8.1-02
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.tchin.evaluation.calibration import Dist, nll
from src.tchin.model import temporal_basis as tb
from src.tchin.models.baselines import deep
from src.tchin.train import hybrid as hy
from src.tchin.train import run_p0 as rp
from src.tchin.train.fit import fit_tchin
from tests.unit.tchin.test_run_p0 import _write_configs, _write_snapshot
from tests.unit.tchin.test_tchin_fit import CPU, SMALL, data

HYBRID = {"base": "garch_t", "pairs": False, "lookback": 20, "q": 4, "rank": 2, "lr": 1e-2, "batch_size": 64,
          "val_every": 5, "patience": 4, "max_steps": 40}


def _plant_signal(root, version):
    """Make the next returns depend on the known US column, which GARCH does not use."""
    path = root / "clean" / version / "dataset.parquet"
    f = pd.read_parquet(path)
    for h in (1, 5):
        f[f"y_h{h}"] += 3 * f["us_x_close__ret"]
    f.to_parquet(path, index=False)
    m = root / "manifests" / f"{version}.json"
    m.write_text(json.dumps({**json.loads(m.read_text("utf-8")), "sha256": rp.mf.sha256_file(path)}), encoding="utf-8")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("hybrid")
    snap = _write_snapshot(root / "data")
    _plant_signal(root / "data", snap["version"])
    b, s = _write_configs(root, snap["p_start"])
    cfg = yaml.safe_load(b.read_text(encoding="utf-8"))
    cfg["batches"][3] = ["hist_mean", "garch_t", "tchin_hybrid"]
    cfg["models"]["garch_t"] = [{"p": 1, "q": 1}, {"p": 2, "q": 1}]
    cfg["models"]["tchin_hybrid"] = [HYBRID, {**HYBRID, "lookback": 30}]
    b.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return {"root": root, "b": b, "s": s, **snap}


@pytest.fixture
def patched(monkeypatch):
    layout = tb.GroupLayout(("own", "us"), np.array([0, 0, 0, 1, 1]), np.array([True, False, False, True, False]),
                            (1,), {0: frozenset({0}), 1: frozenset({1})})
    monkeypatch.setattr(tb, "load_layout", lambda columns: layout)
    monkeypatch.setattr(deep, "resolve_device", lambda: CPU)
    monkeypatch.setattr(hy, "COLD_START_DAYS", 80)
    return monkeypatch


def run(env, run_id):
    out = rp.run_p0(snapshot=env["version"], batch=3, run_id=run_id, baseline_path=env["b"], splits_path=env["s"],
                    data_root=env["root"] / "data", out_root=env["root"] / "experiments")
    p = pd.read_parquet(out / "predictions.parquet")
    key = ["horizon", "date"]
    return (*(p[p.model == m].set_index(key).sort_index() for m in ("garch_t", "tchin_hybrid")),
            pd.read_csv(out / "hybrid.csv"))


def test_lambda_zero_is_exactly_the_base_model_of_the_same_run(env, patched):
    patched.setattr(hy, "LAMBDAS", (0.0,))
    base, hybrid, _ = run(env, "zero")
    assert len(base) and base.index.equals(hybrid.index)
    for c in ("y", "loc", "scale", "df"):
        np.testing.assert_allclose(hybrid[c], base[c], rtol=1e-12, err_msg=c)


def test_runner_corrects_the_location_only_and_records_lambda(env, patched):
    patched.setattr(hy, "LAMBDAS", (1.0,))
    base, hybrid, info = run(env, "one")
    assert (info.best_step > 0).any()
    late = base.index.get_level_values("date") >= base.index.get_level_values("date").max() - pd.Timedelta(days=80)
    err = {n: ((d.y - d["loc"]) ** 2)[late].loc[1].mean() for n, d in (("base", base), ("hybrid", hybrid))}
    assert err["hybrid"] < 0.8 * err["base"], err
    for c in ("scale", "df"):
        np.testing.assert_allclose(hybrid[c], base[c], rtol=1e-12)
    assert len(info) == hybrid.groupby(["horizon", "fold"]).ngroups and set(info["lambda"]) == {1.0}
    assert (info.cold_start_rows >= 80).all() and np.isfinite(info[["base_nll_train", "base_nll_search"]]).all().all()


def test_base_forecasts_never_use_later_days(env):
    f = pd.read_parquet(env["root"] / "data" / "clean" / env["version"] / "dataset.parquet").iloc[:400]
    dates, feats = pd.DatetimeIndex(f.trade_date), [c for c in f if c.startswith(("kr_", "us_"))]
    g = f.copy()
    g.loc[300:, [c for c in feats if c.endswith("__ret")]] = 0.5
    for h in (1, 5):
        g.loc[300 - h:, f"y_h{h}"] = 9.0  # every label that ends on or after day 300
    # elastic net style leakage would come through labels, GARCH leakage through returns: arimax uses both
    for name, grid in (("garch_t", [{"p": 1, "q": 1}]), ("arimax", [{"p": 1, "q": 0}])):
        a, b = (hy.base_forecasts(x, dates, feats, name, grid, (1, 5), [100, 200, 300], 400) for x in (f, g))
        assert np.isnan(a.loc[:, :100]).all() and np.isfinite(a.loc[:, 100:]).all()
        for m in ("loc", "scale", "df"):
            x, y = getattr(a, m), getattr(b, m)
            np.testing.assert_array_equal(x[:, :300], y[:, :300])
        assert not np.array_equal(a.scale[:, 301:], b.scale[:, 301:]) or not np.array_equal(a.loc[:, 301:], b.loc[:, 301:])


def test_block_starts_extend_back_to_the_cold_start():
    assert hy.block_starts([1659, 1909, 2159], 250) == [659, 909, 1159, 1409, 1659, 1909, 2159]


def test_correction_learns_what_the_base_misses_and_starts_at_zero():
    X, miss, layout, y, fit, val = data(4600, 4000)
    known = 0.3 * np.ones_like(y)  # a base with a wrong level that knows nothing about the signal
    base = (known, np.full_like(y, 0.8), np.full_like(y, 8.0))
    zero = fit_tchin(X, miss, np.arange(4000), fit, None, layout, SMALL, CPU, [0, 0], base).forecast()[0]
    assert np.nanmax(np.abs(zero)) == 0
    out = fit_tchin(X, miss, np.arange(4000), fit, val, layout, {**SMALL, "patience": 20}, CPU, base=base)
    delta, test = out.forecast()[0], slice(4300, 4600)
    v = np.flatnonzero(np.isfinite(val[:, 0]))
    assert hy.choose_lambda(val[v, 0], known[v, 0], delta[v, 0], base[1][v, 0], base[2][v, 0]) >= 0.75
    r2 = 1 - ((y - known - delta)[test, 0] ** 2).mean() / y[test, 0].var()
    assert r2 > 0.5, r2
    base[0][:50] = np.nan
    with pytest.raises(ValueError, match="no base forecast"):
        fit_tchin(X, miss, np.arange(4000), fit, val, layout, SMALL, CPU, base=base)


def test_choose_lambda_prefers_the_base_on_ties_and_when_the_correction_hurts():
    y = np.random.default_rng(0).standard_normal(200)
    z, one, df = np.zeros(200), np.ones(200), np.full(200, 6.0)
    assert hy.choose_lambda(y, z, z, one, df) == 0.0
    assert hy.choose_lambda(y, z, -y, one, df) == 0.0
    assert hy.choose_lambda(y, z, 2 * y, one, df) == 0.5


def test_simple_ensemble_averages_common_rows():
    d = pd.bdate_range("2020-01-01", periods=3)
    a = pd.DataFrame({"model": "a", "horizon": 1, "fold": 0, "date": d, "y": 0.1, "loc": 0.0, "scale": 1.0, "df": 4.0})
    b = a.assign(model="b", loc=0.2, scale=3.0, df=8.0)
    e = hy.simple_ensemble(a, b.iloc[:2], "mix")
    assert len(e) == 2 and set(e.model) == {"mix"}
    np.testing.assert_allclose(e[["loc", "scale", "df"]], [[0.1, 2.0, 6.0]] * 2)
    assert np.isfinite(nll(e.y.to_numpy(), Dist("t", *(e[c].to_numpy() for c in ("loc", "scale", "df")))))
    with pytest.raises(ValueError, match="labels"):
        hy.simple_ensemble(a, b.assign(y=0.5), "mix")


def test_hybrid_config_copies_the_base_and_pure_grids():
    g = {n: yaml.safe_load((rp.REPO_ROOT / "configs" / f"{n}.yaml").read_text("utf-8"))["models"]
         for n in ("baseline", "pure", "hybrid")}
    assert g["hybrid"]["garch_t"] == g["baseline"]["garch_t"]
    for p in ("p1", "p2", "p3"):
        h = g["hybrid"][f"tchin_hybrid_{p}"]
        assert {c["base"] for c in h} == {"garch_t"}
        assert [{k: v for k, v in c.items() if k != "base"} for c in h] == g["pure"][f"tchin_{p}"]


def test_torch_is_deterministic_for_the_pure_model_with_the_new_argument():
    X, miss, layout, _, fit, val = data()
    a, b = (fit_tchin(X, miss, np.arange(900), fit, val, layout, {**SMALL, "max_steps": 20}, CPU, **kw).forecast()
            for kw in ({}, {"base": None}))
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)
    assert torch.get_default_dtype() == torch.float32
