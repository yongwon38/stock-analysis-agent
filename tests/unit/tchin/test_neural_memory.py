import torch

from experiments.neural_fd_gl_chin.memory.run import Attention, build
from src.tchin.neural.config import read


def test_attention_ignores_missing_days_and_keeps_variables_apart():
    torch.manual_seed(0)
    net = Attention(8, 60)
    x = torch.randn(3, 60, 36)
    mask = torch.ones(3, 60, dtype=torch.bool)
    mask[:, :20] = False
    base = net(x, mask)[0]
    y = x.clone()
    y[:, :20] = 99.0
    torch.testing.assert_close(net(y, mask)[0], base)
    y = x.clone()
    y[:, 40, 5] += 2.0
    moved = (net(y, mask)[0] - base).abs().amax((0, 2)) > 1e-6
    assert moved[5] and moved.sum() == 1


def test_variants_change_only_the_history():
    c = read()
    nets = {}
    for v in "ABC":
        torch.manual_seed(0)
        nets[v] = build(v)("N6", c)
    a, b = nets["A"].state_dict(), nets["B"].state_dict()
    assert [k for k in a if not torch.equal(a[k], b[k])] == ["history.strength"]
    rest = {k for k in a if not k.startswith("history.")}
    assert rest == {k for k in nets["C"].state_dict() if not k.startswith("history.")}
    assert all(torch.equal(a[k], nets["C"].state_dict()[k]) for k in rest)


def test_lag_products_match_the_written_formula():
    from experiments.neural_fd_gl_chin.memory.lag_basis import LagProducts

    torch.manual_seed(0)
    net = LagProducts(read()).eval()
    x = torch.randn(2, 60, 36)
    u = torch.cat([x[:, -1, :, None], torch.stack([x.flip(1)[:, :, f] @ net.psi for f in range(36)], 1)], 2).flatten(1)
    v, w, n = net.project, net.head.weight[0], net.own
    y = net.main(u[:, :n])[:, 0]
    for r in range(8):
        a, b = u[:, :n] * v[:n, r], u[:, n:] * v[n:, r]
        y = y + w[r] * sum((a[:, j, None] * a[:, j + 1 :]).sum(1) for j in range(n)) + w[8 + r] * a.sum(1) * b.sum(1)
    torch.testing.assert_close(net(x, None)[0], y, rtol=1e-3, atol=1e-4)
