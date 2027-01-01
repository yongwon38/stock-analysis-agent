import numpy as np
import torch

from experiments.neural_fd_gl_chin.lag.model import LagCHIN, RowsPanel, statistics, summaries
from src.tchin.neural.config import read
from src.tchin.neural.train import predict


def test_formula():
    torch.manual_seed(0)
    k = 36 * 9
    net = LagCHIN(read(), torch.zeros(k), torch.ones(k), 0.1, 0.01)
    torch.nn.init.normal_(net.main.weight)
    x = torch.randn(2, 60, 36) * 0.3
    u = summaries(x, net.psi).clamp(-5, 5)
    torch.testing.assert_close(u[:, 9 * 7 + 3], (x[:, :, 7].flip(1) @ net.psi[:, 2]))  # variable 7, third spline, newest day first
    n, v, w = net.own, net.project, net.head
    y = net.main(u[:, :n])[:, 0]
    for r in range(8):
        a, b = u[:, :n] * v[:n, r], u[:, n:] * v[n:, r]
        y = y + w[r] * sum((a[:, j, None] * a[:, j + 1 :]).sum(1) for j in range(n)) + w[8 + r] * a.sum(1) * b.sum(1)
    out, reg = net(x, None)
    torch.testing.assert_close(out, y, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(reg, 0.1 * net.main.weight.square().sum() + 0.01 * (v.square().sum() + w.square().sum()))


def test_no_later_day_other_stock_or_later_statistics():
    c = {**read(), "batch_size": 64}
    n = 90
    x = np.random.default_rng(0).standard_normal((2 * n, 36))
    stock, day, rows = np.repeat([0, 1], n), np.tile(np.arange(n), 2), np.array([75, 80])

    def run(x):
        p = RowsPanel(x, np.zeros(2 * n), stock, day, "cpu")
        p.scale(np.arange(70))
        torch.manual_seed(0)
        net = LagCHIN(c, *statistics(p, 60), 0, 0)
        torch.nn.init.normal_(net.main.weight)
        return predict(net, p, rows, c)

    base, later, past = run(x), x.copy(), x.copy()
    later[81:] = 40.0
    torch.testing.assert_close(run(later), base)
    past[72] += 3.0
    assert (run(past) - base).abs().max() > 1e-3
