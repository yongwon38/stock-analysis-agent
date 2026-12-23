"""All terms + baseline/context = prediction, for every configuration of the core.

# REQ: SPEC-§9-01, SPEC-§9-09, PAPER-§6.1-07, SPEC-§2.3-02~05, SPEC-§3.1-02, SPEC-§3.1-04
"""
from __future__ import annotations

import pytest
import torch

from src.tchin.model.interactions import CoreConfig
from src.tchin.model.temporal_basis import TemporalBasis
from tests.test_basis import toy
from tests.test_parity import LOOKBACK, randomized

CONFIGS = [
    CoreConfig(rank=3, pairs=False),
    CoreConfig(rank=3),
    CoreConfig(rank=3, gate="signed", triples=((0, 1, 2),)),
    CoreConfig(rank=3, gate="scalar", pooling="shared"),
    CoreConfig(rank=3, pooling="independent", share_projection=True),
    CoreConfig(rank=3, encoder="tcn", gate="signed"),
]


def setup(cfg):
    X, miss, layout = toy()
    basis, z = TemporalBasis.fit(X, miss, torch.arange(300), layout, LOOKBACK, 8)
    model = randomized(basis, cfg)
    v = basis.day_values(X, miss)

    def inputs(rows):
        win = v[rows[:, None] + torch.arange(-LOOKBACK + 1, 1)]
        return z[rows], win

    ref_z, ref_v = inputs(torch.arange(29, 300))
    return model, inputs, ref_z, ref_v


@pytest.mark.parametrize("cfg", CONFIGS)
def test_ledger_is_complete(cfg):
    model, inputs, ref_z, ref_v = setup(cfg)
    z, v = inputs(torch.arange(300, 400))
    dist, terms = model(z, ref_z, v, ref_v), model.terms(z, ref_z, v, ref_v)
    for head, value in (("mu", dist.loc), ("s", dist.log_scale)):
        t = terms[head]
        parts = [t.main, *t.inter.values(), *t.context.values()]
        assert torch.allclose(t.bias + sum(p.sum(1) for p in parts), value)
        assert bool(t.context) == (cfg.gate != "none")  # context is a separate entry, never merged


@pytest.mark.parametrize("cfg", CONFIGS)
def test_main_effects_average_to_zero_on_the_reference(cfg):
    model, inputs, ref_z, ref_v = setup(cfg)
    main = model.terms(ref_z, ref_z, ref_v, ref_v)["mu"].main
    assert main.mean(0).abs().max() < 1e-8


def test_gate_is_bounded_centered_and_blind_to_masked_context():
    model, inputs, ref_z, ref_v = setup(CONFIGS[2])
    gate = model.gates["2"]
    g = gate(ref_z, ref_z)
    assert gate.raw(ref_z).abs().max() < 1 and g.mean(0).abs().max() < 1e-10
    z, _ = inputs(torch.arange(300, 400))
    z2 = z.clone()
    z2[:, model.encoders["mu"].column_group == 2] += 1.0  # move context variable 2 only
    changed = (gate(z2, ref_z) - gate(z, ref_z)).abs().amax(dim=(0, 2)) > 1e-9
    atoms = model.inter["mu2"].atoms.tolist()
    for moved, atom in zip(changed.tolist(), atoms, strict=True):
        assert moved == (2 not in atom and 0 not in atom)  # group 0 masks 2 as a derived path


def test_partial_pooling_penalty_and_shared_limit():
    model, *_ = setup(CONFIGS[1])
    b = model.beta["mu"]
    assert torch.isclose(b.omega_h(), b.delta.square().sum() / (2 * b.tau**2))
    shared, *_ = setup(CONFIGS[3])
    beta = shared.beta["mu"]()
    assert torch.equal(beta[:, 0], beta[:, 2]) and shared.beta["mu"].omega_h() == 0
