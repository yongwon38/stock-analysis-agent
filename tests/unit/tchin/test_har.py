"""HAR size: the tails are recovered, better sizes win, the gates read the right numbers. The 13 groups are the 22 without nine."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tchin.ra import run as rr
from src.tchin.rb import har as H

C = yaml.safe_load(H.CONFIG.read_text(encoding="utf-8"))


def test_degrees_of_freedom_are_recovered():
    x = np.random.default_rng(0).standard_t(6, 60000) * np.sqrt(4 / 6)
    assert abs(H.freedom(x) - 6) < 0.6


def test_the_true_size_wins_and_covers_80_percent():
    rng = np.random.default_rng(1)
    n, nu = 4000, 6.0
    s = np.exp(rng.normal(0, 0.5, n)) * 0.02
    y = s * rng.standard_t(nu, n) * np.sqrt((nu - 2) / nu)
    t = pd.DataFrame({"h": 1, "day": np.arange(n), "y": y, "v": y ** 2, "R0": 0.0, "R1-sparse 13": 0.0, "HAR": np.log(s ** 2), "nu_har": nu, "GARCH-t": np.log(np.mean(s ** 2)), "nu": nu})
    rows, gain = H.compare(t, 20)
    one = lambda k: pd.DataFrame({"model": ["R0", "R1-sparse"], "score": [1.0, k], "better_folds": [9, 9], "accepted": ["", "False"]})  # noqa: E731
    got = H.decide(rows, gain, one(1.003), one(1.0), C["gates"])
    assert got["C_size"]["passed"] and abs(got["C_size"]["coverage80"] - 0.8) < 0.02
    assert not got["A_fewer_groups"]["passed"] and not got["B_replaces_R0"]["passed"]
    assert H.decide(rows, gain, one(1.001), one(1.0), C["gates"])["A_fewer_groups"]["passed"]


def test_thirteen_groups_are_the_22_without_nine():
    new, old = (rr.load_config(Path(f"configs/ra_tchin_g{k}.yaml")) for k in (13, 22))
    gone = {"hynix", "hynix_volume", "nvda", "tsm", "asml", "mu", "amd", "aapl", "dxy", "usd_jpy"}
    assert set(old["series"]) - set(new["series"]) == gone and all(old["series"][k] == v for k, v in new["series"].items())
    assert new["domain_pairs"] == [p for p in old["domain_pairs"] if not gone & set(p)] and len(new["domain_pairs"]) == 14
    assert new["trials"] == old["trials"] and new["acceptance"] == old["acceptance"]
