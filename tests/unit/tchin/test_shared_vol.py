"""B2 in the shared hierarchy: the expected sd uses the past only, moments without it are those of the old test, labels and gates are as fixed."""
import numpy as np
import pandas as pd
import pytest

from src.tchin.rb import shared as H
from src.tchin.rb import shared_vol as R

C, BASE = R.config()


def market(seed=0, A=6, n=1600):
    rng = np.random.default_rng(seed)
    s = 0.02 * np.exp(np.repeat(rng.normal(0, 0.5, (A, n // 100)), 100, axis=1))
    noise = np.full((A, n), np.nan)
    noise[:, :-1] = rng.normal(size=(A, n - 1)) * s[:, 1:]
    return s, noise, s ** 2 * rng.gamma(3, 1 / 3, (A, n)), np.ones((A, n), bool)


def test_expected_sd_uses_the_past_only_and_has_the_right_size():
    s, noise, hl, member = market()
    starts = [500, 750, 1000, 1250, 1500]
    one = R.expected_sd(hl, noise, member, starts, C["sd"])
    noise2, hl2 = noise.copy(), hl.copy()
    noise2[:, 1250:], hl2[:, 1251:] = noise2[:, 1250:] * 9, hl2[:, 1251:] * 9   # noise[:, 1250] is realized on day 1251
    two = R.expected_sd(hl2, noise2, member, starts, C["sd"])
    assert np.isnan(one[:, :500]).all() and np.isfinite(one[:, 500:]).all() and np.allclose(one[:, 500:1251], two[:, 500:1251])
    assert abs(np.mean(one[:, 600:] ** 2) / np.mean(s[:, 600:] ** 2) - 1) < 0.15


def test_labels():
    q = R.labels(C, BASE)
    assert len(q) == 22 and sum(x[0] == "null" for x in q) == 3 and sum(x[1] == "proportional" for x in q) == 3
    assert q[:17] == [(*x, 0) for x in H.cells(BASE)]
    assert not set(C["seeds"]) & set(BASE["seeds"])
    new, old = C["gates"], BASE["gates"]
    assert new["finds"] == old["finds"] and new["sharing_helps"]["at_least"] == old["sharing_helps"]["at_least"] and new["sharing_helps"]["seeds_positive"] == old["sharing_helps"]["seeds_positive"]
    assert new["quiet"]["variance_of_correction_at_most"] == old["quiet"]["variance_of_correction_at_most"] and list(new["harmless"].values()) == list(old["harmless"].values())


def test_null_draws_differ_and_the_noise_keeps_its_size():
    _, noise, _, member = market()
    todo = [(6, "null", "none", 0.0, k) for k in range(3)]
    truth, label = R.plant(todo, noise, member, [{}] * 6, np.ones(6, bool), BASE)
    assert (truth == 0).all() and np.allclose(np.abs(label), np.abs(noise)[None], equal_nan=True)
    assert np.isfinite(label[0, 0, :-1]).all() and not np.allclose(label[0, 0, :-1], label[1, 0, :-1]) and not np.allclose(label[1, 0, :-1], label[2, 0, :-1])


def test_standardized_residuals_do_not_read_the_input_as_a_signal():
    """Noise that grows with |z|: the spread of the estimate exceeds what the model assumes, and dividing by the sd removes it."""
    rng, ratio = np.random.default_rng(3), {"plain": [], "vol": []}
    for _ in range(60):
        z = rng.standard_normal((4, 800, 2))
        s = np.sqrt(0.2 + z[:, :, 0] ** 2)
        e, rows = rng.standard_normal((4, 800)) * s, [np.arange(800)] * 4
        for tag, x in (("plain", e), ("vol", e / s)):
            m = R.moments(x, rows, list(z), 800)
            ratio[tag].append(m["r"][:, 0].sum() ** 2 / m["g"][:, 0, 0].sum() / (m["yy"] / m["n"]))
    assert np.mean(ratio["plain"]) > 1.7 and np.mean(ratio["vol"]) < 1.5


def table(**over):
    rows = []
    base = {"S2": 0.6, "S0": 0.6, "P2": 0.55, "P0": 0.55, "alone": 0.3, "alone_B2": 0.3}
    for seed in C["seeds"]:
        for s, share, rho, draw in R.labels(C, BASE):
            for m, k in base.items():
                kind = "null" if s == "null" else share if share in ("samsung_only", "proportional") else "other" if s in BASE["signals"]["other_shape"] else "main"
                k = over.get(kind, k) if m == "S2" else k
                rows.append({"seed": seed, "signal": s, "sharing": share, "strength": rho, "draw": draw, "model": m, "who": "samsung", "recovery": np.nan if s == "null" else k, "correction_share": over.get("null", 0.0001) if s == "null" else 0.01})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("over, failed", [({}, set()), ({"null": 0.001}, {"quiet"}), ({"samsung_only": 0.15}, {"harmless"}), ({"other": -0.1}, {"harmless", "not_worse_than_simple"}), ({"proportional": 0.45}, {"proportional"}),
                                          ({"main": 0.35}, {"finds", "sharing_helps", "not_worse_than_simple"})])
def test_gates(over, failed):
    got = R.judge(table(**over), C, BASE)
    assert {k for k, x in got["passed"].items() if not x} == failed and got["all_passed"] == (not failed)
