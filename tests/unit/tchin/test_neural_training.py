from unittest.mock import MagicMock, patch

import numpy as np
import torch

from experiments.neural_fd_gl_chin.training.run import TrainingPanel, fit_trace, settings
from src.tchin.neural import train


def test_only_one_change():
    base = settings("")
    for k, field in zip("ABC", ["rms", "weight_decay", "patience"], strict=True):
        c = settings(k)
        assert [x for x in base if base[x] != c[x]] == [field]
    assert base["patience"] == 5 and base["weight_decay"] == 0.0001
    assert base["epochs"] == 50 and base["seed"] == 0 and base["half_life"] == 1250


def test_scale_excludes_future_and_recomputes():
    x = np.array([[1], [2], [np.nan], [3], [4], [1e8]])
    p = TrainingPanel(x, np.zeros(6), np.zeros(6), np.arange(6), "cpu")
    p.rms = True
    p.scales = []
    for n in [4, 5]:
        p.scale(np.arange(n))
        torch.testing.assert_close(p.z[:n].square().mean(), torch.tensor(1.0))
        assert p.z[2] == 0
    np.testing.assert_allclose(np.ravel(p.scales), np.sqrt([3 / 4, 4 / 5]), rtol=1e-6)


def test_optimizer_and_patience():
    x = np.ones((12, 36))
    p = TrainingPanel(x, np.zeros(12), np.zeros(12), np.arange(12), "cpu")
    parts = dict(
        fit=np.arange(6), search=np.arange(6, 9), refit=np.arange(9), test=np.arange(9, 12)
    )
    for tag, epochs, decay in [("B", 6, 0.001), ("C", 11, 0.0001)]:
        checkpoint = MagicMock()
        checkpoint.exists.return_value = False
        with (
            patch.object(train, "predict", return_value=torch.zeros(3)),
            patch.object(torch, "save"),
            patch.object(torch.optim, "AdamW", wraps=torch.optim.AdamW) as opt,
        ):
            _, info, curve = fit_trace("N2", p, parts, settings(tag), checkpoint)
            assert len(curve) == epochs and info["best_epoch"] == 1
            assert [call.kwargs["weight_decay"] for call in opt.call_args_list] == [decay, decay]


def test_calibration_boundary_and_weights():
    from experiments.neural_fd_gl_chin.training import analyse as analysis

    # Two panel rows at day 0, one at day 1. Day 2 label arrives at test start.
    data = dict(
        day=np.array([0, 0, 0, 1, 2, 3]),
        win=np.array([0, 0, 0, 0, 0, 1]),
        dates=np.arange(5),
        sam=np.array([0, 0, 1, 0, 0, 0], dtype=bool),
        z=np.array([0.0, 0.0, 20.0, 1.0, 50.0, 50.0]),
    )
    for m in analysis.RAW:
        data[m] = np.ones(6)
    with patch.object(analysis, "K", range(2)):
        analysis.calibrate(data)
    for m in analysis.RAW:
        np.testing.assert_array_equal(data[m + "~"], [1.0, 1.0, 1.0, 1.0, 1.0, 0.5])
    assert analysis.coefficient(np.array([-1.0]), np.ones(1), np.ones(1)) == 0
    assert analysis.coefficient(np.array([2.0]), np.ones(1), np.ones(1)) == 1


def test_paired_blocks_against_direct_indices():
    from experiments.neural_fd_gl_chin.training import analyse as analysis

    a = np.arange(1, 226, dtype=float).reshape(75, 3)
    for b in (20, 60):
        with patch.dict(analysis.R["inference"], draws=100):
            samples = analysis.resample(a, b)
        start = np.random.default_rng(0).integers(75, size=(100, (75 + b - 1) // b))
        ix = (start[:, :, None] + np.arange(b)).reshape(100, -1)[:, :75] % 75
        sums = a[ix].sum(1)
        np.testing.assert_allclose(samples, 100 * (1 - sums[:, 1:] / sums[:, :1]))
