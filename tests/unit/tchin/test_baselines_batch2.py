"""Batch-2 deep baselines (TCN, iTransformer, TimeXer). Synthetic data, tiny networks, CPU allowed.

# REQ: SPEC-§8.2-01, PAPER-§7.1-08, SPEC-§1.2-02, SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-03
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.tchin.models.baselines import deep
from src.tchin.train import run_p0 as rp
from tests.unit.tchin.test_run_p0 import BASELINE_YAML, _write_configs, _write_snapshot

L, D, H = 60, 7, 3
ARCH = {
    "tcn": {"encoder_hidden_size": 8, "decoder_hidden_size": 8},
    "itransformer": {"hidden_size": 16, "n_heads": 2, "d_ff": 16},
    "timexer": {"hidden_size": 16, "n_heads": 2, "d_ff": 16},
}
TRAIN = {"lr": 0.001, "batch_size": 32, "max_steps": 5, "val_every": 1, "patience": 2, "seed": 0}


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(deep, "resolve_device", lambda allow_cpu=False: torch.device("cpu"))


def _data(n=400):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, D)).astype(np.float32)
    Y = np.column_stack([0.3 * X[:, 2] + rng.standard_normal(n) for _ in range(H)])
    Y[-5:, 2] = np.nan  # an immature long-horizon label must not drop the row for the other horizons
    return X, Y


def _fit(name, X, Y, **kw):
    Yt, Yv = Y.copy(), Y.copy()
    Yt[300:], Yv[:300] = np.nan, np.nan
    return deep.fit_network(name, X, Yt, Yv, target=0, lookback=L, arch=ARCH[name], **{**TRAIN, **kw})


@pytest.mark.parametrize("name", deep.BATCH2)
def test_deep_models_smoke(name):
    X, Y = _data()
    loc = deep.forecast_block(_fit(name, X, Y), X, L)
    assert loc.shape == (400, H)
    assert np.isnan(loc[: L - 1]).all() and np.isfinite(loc[L - 1 :]).all()


@pytest.mark.parametrize("name", deep.BATCH2)
def test_forecast_uses_only_past_window(name):
    # REQ: SPEC-§1.2-02
    X, Y = _data()
    fit = _fit(name, X, Y)
    base = deep.forecast_block(fit, X, L)
    X2 = X.copy()
    X2[350:] = 9.0
    changed = deep.forecast_block(fit, X2, L)
    np.testing.assert_allclose(changed[L - 1 : 350], base[L - 1 : 350], rtol=1e-4, atol=1e-5)
    assert not np.allclose(changed[350:], base[350:])


@pytest.mark.parametrize("name", deep.BATCH2)
def test_every_feature_reaches_the_forecast(name):
    # REQ: SPEC-§8.2-01 (same input): each input column changes the Samsung forecast
    torch.manual_seed(0)
    net = deep.WindowForecaster(name, H, L, D, 0, ARCH[name]).eval()
    w = torch.randn(4, L, D)
    with torch.no_grad():
        base = net(w.clone())
        for j in range(D):
            w2 = w.clone()
            w2[:, :, j] = torch.randn(4, L)
            assert not torch.allclose(net(w2), base, rtol=0, atol=1e-7), f"column {j} is ignored"


def test_no_future_exog(monkeypatch):
    seen = []
    for name in ("tcn", "timexer"):
        net = deep.WindowForecaster(name, H, L, D, 0, ARCH[name]).eval()
        assert not net.net.futr_exog_list
        real = net.net.forward
        monkeypatch.setattr(net.net, "forward", lambda b, real=real: seen.append(b) or real(b))
        net(torch.randn(2, L, D))
    assert len(seen) == 2 and all(b["futr_exog"] is None for b in seen)


def test_masked_mse_ignores_missing_labels():
    pred = torch.tensor([[1.0, 5.0], [3.0, 7.0]], requires_grad=True)
    y = torch.tensor([[0.0, float("nan")], [0.0, 5.0]])
    loss = deep.masked_mse(pred, y)
    assert loss.item() == pytest.approx(((1 + 9) / 2 + 4) / 2)
    loss.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad[0, 1] == 0


def test_same_seed_same_forecast():
    X, Y = _data()
    a, b = (deep.forecast_block(_fit("tcn", X, Y), X, L) for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_missing_cuda_raises(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        deep.resolve_device()


def test_runner_batch2_end_to_end(tmp_path, monkeypatch):
    snap = _write_snapshot(tmp_path / "data")
    baseline, splits = _write_configs(tmp_path, snap["p_start"])
    grid = "  tcn:\n" + "".join(
        f"    - {{encoder_hidden_size: {w}, decoder_hidden_size: 8, lr: 0.001, batch_size: 32, max_steps: 6, "
        f"val_every: 1, patience: 2, seed: 0}}\n" for w in (4, 8))
    baseline.write_text(BASELINE_YAML.replace("seeds:\n", grid + "seeds:\n"), encoding="utf-8")
    calls = []
    real = deep.fit_network
    monkeypatch.setattr(deep, "fit_network", lambda name, X, Y, Yv, **kw: calls.append((Y, Yv, kw)) or
                        real(name, X, Y, Yv, **kw))
    out = rp.run_p0(snapshot=snap["version"], batch=2, models=["tcn"], run_id="deep", baseline_path=baseline,
                    splits_path=splits, data_root=tmp_path / "data", out_root=tmp_path / "exp", argv=["t"])
    pred = pd.read_parquet(out / "predictions.parquet")
    assert set(pred["model"]) == {"tcn", "hist_mean"}
    deep_rows = pred[pred["model"] == "tcn"]
    assert np.isfinite(deep_rows[["loc", "scale", "df"]].to_numpy()).all()
    assert set(deep_rows["residual_source"]) == {"external"}
    assert (pd.DatetimeIndex(pred["date"]) < pd.Timestamp(snap["p_start"])).all()
    n_folds = pred["fold"].nunique()
    search = [c for c in calls if c[1] is not None]
    assert len(search) == 2 * n_folds  # one joint fit per config and fold, shared by both horizons
    assert len(calls) - len(search) <= 2 * n_folds
    for Y, Yv, _ in search:  # no row is both a training and an early-stopping label
        assert not (np.isfinite(Y) & np.isfinite(Yv)).any()
