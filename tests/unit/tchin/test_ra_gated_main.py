"""Comparison model with market-dependent main effects (approved change of RA-SPEC-§7-06, DEVIATIONS.md)."""
import numpy as np
import pytest
import torch

from src.tchin.ra import training as tr
from src.tchin.ra.chin import ModelConfig, RATchin
from src.tchin.ra.features import StageData
from src.tchin.ra.gated_main import GatedMainRATchin, ceiling

CFG = ModelConfig(p=4, n_z=3, n_market=2, dropout=0.0)
PAIRS = torch.tensor([[0, 1], [1, 2]])


def nets():
    out = []
    for cls in (RATchin, GatedMainRATchin):
        torch.manual_seed(0)
        out.append(cls(CFG, PAIRS).eval())
    return out


def test_without_the_new_term_it_is_the_paper_model():
    paper, gated = nets()
    x = torch.randn(5, 3), torch.randn(5, 4, 4), torch.randn(5, 2)
    for a, b in zip(paper(*x), gated(*x), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert "main_ctx" not in dict(paper.named_parameters())


def test_terms_add_up_and_the_market_can_flip_the_sign():
    _, net = nets()
    with torch.no_grad():
        net.main_ctx[0, 0, 0, 1] = 1.0
    u = torch.zeros(2, 4, 4)
    u[:, 0, 1] = 1.0
    market = torch.tensor([[2.0, 0.0], [-2.0, 0.0]])
    z = torch.zeros(2, 3)
    t = net.terms(z, u, market)
    assert t["main_gated"][0, 0, 0] > 0 > t["main_gated"][1, 0, 0]
    _, f = net(z, u, market)
    torch.testing.assert_close(f, t["b"] + t["main"].sum(-1) + t["pair"].sum(-1))


def planted(n=1500):
    rng = np.random.default_rng(0)
    u, m = rng.standard_normal((n, 4, 4)), rng.standard_normal((n, 2))
    s = u[:, 0, 1] * np.sign(m[:, 0])
    to = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    data = StageData(to(rng.standard_normal((n, 3))), {4: to(u)}, to(m), {}, {}, ["a", "b", "c"], np.ones(n))
    return data, u, m, s, s + 0.5 * rng.standard_normal(n)


def train(monkeypatch, cls, rho_g):
    data, _, _, s, y = planted()
    monkeypatch.setattr(tr, "RATchin", cls)
    tc = tr.TrainConfig(lr=3e-3, rho_g=rho_g, rho_m=0.1, max_steps=400)
    ens, _ = tr.fit(CFG, tc, data, y[None, :, None], [np.arange(1000)], PAIRS.numpy()[None],
                    steps=np.array([400]), device="cpu")
    hold = np.arange(1000, 1500)
    mu = sum(ens.predict(data, hold))[0, :, 0]
    return 1 - ((s[hold] - mu) ** 2).sum() / (s[hold] ** 2).sum(), mu, ens


def test_only_the_gated_model_learns_a_sign_reversal(monkeypatch):
    paper, _, _ = train(monkeypatch, RATchin, 0.0)
    gated, _, _ = train(monkeypatch, GatedMainRATchin, 0.1)
    assert paper < 0.1 and gated > 0.4


def test_a_large_penalty_gives_back_the_paper_model(monkeypatch):
    _, a, _ = train(monkeypatch, RATchin, 0.0)
    _, b, ens = train(monkeypatch, GatedMainRATchin, 1e3)
    assert (ens.params["main_ctx"] == 0).all()
    np.testing.assert_allclose(a, b, atol=0.02)


def test_ceiling_separates_the_two_forms():
    _, u, m, s, _ = planted()
    got = ceiling(u[:, 0], m, s, np.arange(1000), np.arange(1000, 1500))
    assert got["plain"] == pytest.approx(0, abs=0.05) and got["gated"] > 0.7
