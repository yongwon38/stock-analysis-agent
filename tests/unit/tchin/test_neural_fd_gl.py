from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.tchin.neural.config import MODELS, read
from src.tchin.neural.dataset import Panel, batches, sequences, split
from src.tchin.neural.evaluation import aligned, combine
from src.tchin.neural.interaction import aggregate
from src.tchin.neural.loss import daily
from src.tchin.neural.model import Predictor
from src.tchin.neural.run_neural_fd_gl import main
from src.tchin.neural.synthetic import signals


@pytest.mark.parametrize("name", MODELS[2:])
@torch.no_grad()
def test_forward(name):
    torch.manual_seed(0)
    net = Predictor(name, read()).eval()
    x = torch.randn(4, 60, 36)
    valid = torch.ones((4, 60), dtype=torch.bool)
    valid[:, :12] = False
    y, r = net(x, valid)
    assert y.shape == (4,) and r.ndim == 0 and torch.isfinite(y).all()
    x[:, :12] = 555
    torch.testing.assert_close(net(x, valid)[0], y)
    if hasattr(net, "gate"):
        torch.testing.assert_close(net.gate(x[:, -1]), torch.ones((4, 36)))


def test_formula():
    p = torch.randn(3, 36, 8)
    own = sum(p[:, i] * p[:, j] for i in range(24) for j in range(i + 1, 24))
    cross = sum(p[:, i] * p[:, j] for i in range(24) for j in range(24, 36))
    torch.testing.assert_close(aggregate(p), torch.cat((own, cross), 1), atol=5e-5, rtol=1e-5)
    p[:, :24] = 0
    assert not aggregate(p).any()


def test_boundary():
    x = torch.arange(6.0).reshape(-1, 1)
    z, valid = sequences(
        x,
        torch.tensor([0, 0, 0, 1, 1, 1]),
        torch.tensor([0, 1, 2, 1, 2, 3]),
        torch.tensor([0, 3, 4]),
        3,
    )
    assert valid.tolist() == [[False, False, True], [False, False, True], [False, True, True]]
    assert z[:, :, 0].tolist() == [[0, 0, 0], [0, 0, 3], [0, 3, 4]]


def test_split():
    day = np.tile(np.arange(90), 2)
    u = SimpleNamespace(
        day=day,
        member=np.ones(180, bool),
        samsung=np.arange(180) >= 90,
        d=SimpleNamespace(dates=range(90)),
        base={"window": {"search": 20}},
    )
    a = split(u, 70, 80, 5, np.zeros(180))
    assert a["fit"].max() == 44 and a["refit"].max() == 64
    assert a["search"].tolist() == list(range(50, 65))
    assert len(a["test"]) == 20


def test_panel():
    x = np.arange(10, dtype="float32")[:, None]
    p = Panel(x, np.zeros(10), np.zeros(10), np.arange(10), "cpu")
    p.scale(np.arange(8))
    before = p.z.clone()
    p.x[8:] = 1e5
    p.scale(np.arange(8))
    torch.testing.assert_close(p.z[:8], before[:8])


def test_day_weight():
    day = np.array([1, 1, 2, 3, 3, 3, 4])
    parts = list(batches(day, np.arange(7), 3, np.random.default_rng(1)))
    assert sorted(np.concatenate(parts)) == list(range(7))
    assert sum(len(np.unique(day[i])) for i in parts) == 4
    _, m = daily(torch.tensor([2.0, 2.0, 0.0]), torch.tensor([0, 0, 1]))
    assert m.mean() == 2


def test_transfer():
    u = SimpleNamespace(
        member=np.array([True, True, False, True]), day=np.array([0, 4, 0, 6]), hs=[2]
    )
    s = SimpleNamespace(
        u=u,
        y=np.array([[0.25], [99], [99], [0]]),
        r0=np.zeros((4, 1)),
        unit=np.ones((4, 1)),
        mean=np.zeros((4, 1)),
    )
    args = (s, 0, np.array([3]), np.ones(1))
    assert combine(*args, [], 6)[1] == 0
    assert combine(*args, [(np.arange(3), np.ones(3))], 6)[1] == 0.25


def test_alignment():
    a = np.array([2, 1])
    assert aligned(a, a, np.array([1, 2])).tolist() == [1, 2]
    with pytest.raises(ValueError):
        aligned(a, a, np.array([2, 3]))


def test_signals():
    x, day, stock, targets = signals(0)
    assert np.all(x[day == 2, 24:] == x[2, 24:])
    assert not targets["noise"].any()
    assert np.all(targets["subgroup"][stock % 3 != 0] == 0)


def test_no_default_training(capsys):
    main([])
    assert "--check" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--train"])
    with pytest.raises(SystemExit):
        main(["--train", "--check"])


def test_time_weight_survives_single_day_batches():
    from src.tchin.neural.loss import objective

    earlier = objective(torch.ones(2), torch.tensor([0, 0]), 1250, 1250, 0.75)
    later = objective(torch.ones(1), torch.tensor([1250]), 1250, 1250, 0.75)
    torch.testing.assert_close(earlier * 2, later)


def test_report_from_fixed_predictions(tmp_path, monkeypatch):
    import pandas as pd

    from src.tchin.neural import evaluation

    day = np.tile(np.arange(17), 2)
    at = np.arange(len(day))
    y = np.ones((len(day), 1))
    u = SimpleNamespace(
        day=day,
        member=at < 17,
        samsung=at >= 17,
        z=y,
        hs=[1],
        base={"window": {"first_test": 0, "step": 1}},
    )
    s = SimpleNamespace(u=u, y=y * 2, mean=y * 0, unit=y * 2)
    base = tmp_path / "base.npz"
    np.savez(base, at=at, **{"M0/A/1": y[:, 0] * 0.25, "M3/A/1": y[:, 0] * 0.5})
    monkeypatch.setattr(evaluation, "BASE", base)
    for k in range(17):
        np.savez(tmp_path / f"N1_1_{k}.npz", at=at[day == k], forecast=np.ones(2))
    evaluation.evaluate(s, dict(draws=10, seed=0), tmp_path, ["N1"], [1])
    report = tmp_path / "reports/N1_1"
    scores = pd.read_csv(report / "scores.csv")
    assert (scores[scores.model == "N1"].r2 == 1).all()
    comparisons = pd.read_csv(report / "comparisons.csv")
    assert (comparisons[comparisons.against == "M3"].gain == 0.25).all()
