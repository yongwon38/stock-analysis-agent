"""Volatility-standardized residuals: past only, equal to the RA-TCHIN lasso without weights, right shapes of correction, gates as fixed."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.tchin.ra import run as rr
from src.tchin.ra import warmstart as ws
from src.tchin.rb import vol_residual as R

C = yaml.safe_load(R.CONFIG.read_text(encoding="utf-8"))
SD = C["sd"]


class Inp:
    """Three series with one lag basis; the transforms do not depend on the fitting end."""

    def __init__(self, n=1500, seed=0):
        rng = np.random.default_rng(seed)
        self.device, self.lookback, self.p = "cpu", 20, 3
        self.layout = SimpleNamespace(names=("samsung", "sox", "usd_krw"))
        self.u, self.zz = torch.as_tensor(rng.normal(size=(n, 3, 4)), dtype=torch.float32), torch.as_tensor(rng.normal(size=(n, 2)), dtype=torch.float32)

    def stage(self, end, **_):
        return SimpleNamespace(z=self.zz, u={4: self.u})


CFG = {"domain_pairs": [["sox", "usd_krw"], ["samsung", "sox"]], "trials": [{"r": 4, "budget": 10}], "inner_validation_days": 150, "lookback": 20, "min_anchor_labels": 100}
FOLD = SimpleNamespace(train=range(1100), search=range(150), confirm=range(250), fold_id=0)


def setup(strength=0.0, seed=0):
    kit, rng = R.Kit(Inp(seed=seed), CFG), np.random.default_rng(seed + 9)
    sd = 0.01 * np.exp(np.repeat(rng.normal(0, 0.8, 75), 20))
    s = (kit.inp.u[:, 1, 1] * kit.inp.u[:, 2, 1]).numpy()
    return kit, sd, s, rng.normal(size=1500) * sd


def test_sd_uses_the_past_only():
    rng = np.random.default_rng(0)
    y, hl = rng.normal(0, 0.02, 1500), rng.gamma(2, 1e-4, 1500)
    for make in (lambda a, b: R.forward_har(b, a, 5, SD), lambda a, b: R.forward_garch(a, [5], SD)[5]):
        one = make(y, hl)
        y2, hl2 = y.copy(), hl.copy()
        y2[1200:], hl2[1201:] = y2[1200:] * 9, hl2[1201:] * 9    # y[t] is the return of day t + 1
        assert np.isnan(one[:500]).all() and np.isfinite(one[500:]).all()
        assert np.allclose(one[500:1201], make(y2, hl2)[500:1201])


def test_sd_has_the_right_size():
    rng = np.random.default_rng(1)
    s = 0.02 * np.exp(np.repeat(rng.normal(0, 0.5, 30), 100))
    y = np.r_[rng.normal(size=2999) * s[1:], np.nan]
    got = R.forward_har(s ** 2 * rng.gamma(3, 1 / 3, 3000), y, 5, SD)
    assert 0.9 < np.sqrt(np.mean((got[1000:2990] / np.sqrt(5)) ** 2) / np.mean(s[1000:2990] ** 2)) < 1.1


def test_without_weights_it_is_the_lasso_of_ra_tchin():
    kit, _, s, e = setup()
    rows, y = np.arange(100, 1000), (e / e.std() + 0.4 * s)[100:1000]
    b, m = R.lasso(kit, 1001, (4, 2), rows, y, np.ones(900), 1)
    u = kit.inp.u[rows]
    want = ws.lasso_cv(None, u, torch.as_tensor(kit.pairs), torch.as_tensor(y, dtype=torch.float32), rows, 1)
    assert (b != 0).any() and torch.allclose(b, want, atol=2e-3)
    assert torch.allclose(m, kit.design(1001, (4, 2))[rows].mean(0), atol=1e-5)


def test_the_future_changes_nothing_and_b2_is_capped():
    kit, sd, s, e = setup()
    y = e + 0.004 * s
    one, _ = R.window(kit, rr.Task("a", 1, y), FOLD, sd)
    y2, sd2 = y.copy(), sd.copy()
    y2[1249:] = 5.0
    two, _ = R.window(kit, rr.Task("a", 1, y2), FOLD, sd2)
    assert np.allclose(one["linear"], two["linear"]) and np.allclose(one["chin"], two["chin"]) and (one["chin"] != 0).any()
    sd2[1300:] = 50.0     # a jump of the expected sd in the test days
    cut = R.window(kit, rr.Task("a", 1, y), FOLD, sd2, ("test",), ("B1", "B2"))[0].set_index(["model", "pos"])["chin"]
    old = one[one["segment"] == "test"].set_index(["model", "pos"])["chin"]
    assert np.allclose(cut["B1"], old["B1"])
    late = np.arange(1300, 1500)
    ratio = (cut["B2"] / old["B2"])[late]
    top = np.minimum(sd2, sd[101:1249].max())[late] / sd[late]
    assert np.allclose(ratio, top, rtol=0.05) or (old["B2"][late] == 0).all()


def test_weights_help_when_the_noise_level_changes():
    gain = []
    for seed in range(4):
        kit, sd, s, e = setup(seed=seed)
        true = 0.0025 * s
        q, _ = R.window(kit, rr.Task("a", 1, e + true), FOLD, sd, ("test",), ("B0", "B1", "B2"))
        miss = q.groupby("model").apply(lambda g, t=true: ((t[g["pos"]] - g["chin"]) ** 2).sum(), include_groups=False)
        gain.append(miss["B0"] - miss["B1"])
    assert np.mean(gain) > 0


def table(b0, b1, b2, quiet=0.0):
    rows = []
    for seed in range(1, 6):
        for size in ("constant", "proportional"):
            for rho in (0.01, 0.03):
                rows += [{"label": f"x|{size}|{rho}", "seed": seed, "window": 0, "model": m, "n": 10, "miss": 1 - k, "signal": 1.0, "f2": 0.0, "var_y": 1.0} for m, k in (("B0", b0), ("B1", b1), ("B2", b2))]
        rows += [{"label": "null||0", "seed": seed, "window": 0, "model": m, "n": 10, "miss": 0.0, "signal": 0.0, "f2": quiet * 10, "var_y": 1.0} for m in ("B0", "B1", "B2")]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("values, candidate", [((0.2, 0.35, 0.4), "B2"), ((0.2, 0.35, 0.25), "B1"), ((0.2, 0.25, 0.25), None), ((0.2, 0.4, 0.4, 0.001), None)])
def test_synthetic_gates(values, candidate):
    assert R.judge_synthetic(table(*values), C["synthetic"]["gates"])[1]["candidate"] == candidate


def test_a_loss_in_one_cell_fails():
    t = table(0.2, 0.5, 0.2)
    t.loc[(t["label"] == "x|proportional|0.03") & (t["model"] == "B1"), "miss"] = 0.9
    got = R.judge_synthetic(t, C["synthetic"]["gates"])[1]
    assert got["B1"]["finds"] and not got["B1"]["harmless"] and got["candidate"] is None


def test_verdict():
    r2, nll, g = pd.Series({"R0": 0.010, "R0-W": 0.011, "B0": 0.009, "B1": 0.012}), pd.Series({"R0": 1.0, "R0-W": 1.0, "B0": 1.0, "B1": 0.9}), C["real"]["confirmed"]
    assert R.verdict(r2, nll, {"R0": 0.1, "R0-W": 0.1}, 9, "B1", g) == "confirmed"
    assert R.verdict(r2, nll, {"R0": 0.1, "R0-W": -0.1}, 9, "B1", g) == "promising"
    assert R.verdict(r2, nll, {"R0": 0.1, "R0-W": 0.1}, 8, "B1", g) == "promising"
    assert R.verdict(r2.replace(0.011, 0.02), nll, {"R0": 0.1, "R0-W": 0.1}, 9, "B1", g) == "stop"
