import numpy as np
import pytest
import torch

from src.tchin.neural.config import read
from src.tchin.neural.dataset import Panel
from src.tchin.neural.model import Predictor
from src.tchin.neural.train import predict


@pytest.mark.parametrize("name", ["N4", "N5", "N6"])
def test_forecast_reads_neither_later_days_nor_other_stocks(name):
    c = {**read(), "batch_size": 64}
    rng = np.random.default_rng(0)
    n = 80
    stock, day = np.repeat([0, 1], n), np.tile(np.arange(n), 2)
    x = rng.standard_normal((2 * n, 36))
    rows, fit = np.array([65, 70]), np.arange(60)  # stock 0
    torch.manual_seed(0)
    net = Predictor(name, c)
    for p in net.parameters():  # some layers start at zero and would hide a dependence
        torch.nn.init.normal_(p, std=0.2)

    def run(x):
        p = Panel(x, np.zeros(2 * n), stock, day, "cpu")
        p.scale(fit)
        return predict(net, p, rows, c)

    base = run(x)
    later = x.copy()
    later[71:] = 50.0  # later days of stock 0 and all of stock 1
    torch.testing.assert_close(run(later), base)
    past = x.copy()
    past[62] += 3.0  # an earlier day of stock 0, outside the rows that set the scale
    moved = (run(past) - base).abs().max() > 1e-4
    assert bool(moved) == (name == "N6")


def test_width_factor_uses_only_ended_forecasts_of_the_99_stocks():
    from experiments.neural_fd_gl_chin.complex import analyse as an

    w = an.R["windows"]
    day = np.repeat(np.arange(3 * w), 2)
    a = dict(day=day, win=day // 3, sam=np.tile([False, True], 3 * w), z=np.full(len(day), 0.5), m=np.ones(len(day)))
    a["z"][(day == 2) | a["sam"]] = 90.0  # day 2 ends on the first day of window 1; Samsung never counts
    rows = an.calibrate(a, ["m"])
    assert rows[0]["alpha"] == 1 and rows[1]["alpha"] == 0.5 and rows[1]["rows"] == 2
    np.testing.assert_array_equal(a["m~"][a["win"] == 1], 0.5)


def test_contrasts_are_the_written_family():
    from experiments.neural_fd_gl_chin.complex import analyse as an

    assert len(an.contrasts()) == 22
    assert all(m in an.ALL and r in an.ALL for m, r in an.contrasts())
