"""Accuracy tables of panel runs.

# REQ: PAPER-§7.2-05, SPEC-§7-05
"""
import numpy as np
import pandas as pd
import pytest

from src.tchin.evaluation import panel_compare as pc


def rows(n=300, stocks=3, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame([(day, f"S{i}") for day in pd.bdate_range("2015-01-01", periods=n) for i in range(stocks)],
                     columns=["date", "symbol"])
    y = 0.02 * rng.standard_t(6, len(d))
    return d.assign(model="tchin_p1_n20", horizon=5, group="trained", y=y, loc=0.3 * y, scale=0.015, df=6.0,
                    bench_loc=0.0, bench_scale=0.02, bench_df=6.0)


def test_every_required_metric_is_present_and_a_better_forecast_wins():
    r = pc.accuracy(rows()).iloc[0]
    for k in ("r2_oos", "mae", "rmse", "directional_accuracy", "mcc", "nll", "crps", "coverage_90", "pit_ks_stat",
              "r2_oos_nonoverlap", "nll_diff_lo_b60"):
        assert np.isfinite(r[k]), k
    assert r["r2_oos"] == pytest.approx(1 - 0.7**2) and r["mcc"] == 1.0 and r["nll_diff_hi"] < 0


def test_missing_labels_are_left_out_of_the_scores_only():
    d = rows()
    d.loc[::7, "y"] = np.nan
    assert pc.accuracy(d).iloc[0]["n"] == d["y"].notna().sum()


def test_single_and_panel_are_compared_on_the_same_days():
    p = rows(stocks=1)
    s = p.assign(model="tchin_p1", loc=0.0)
    r = pc.single_vs_panel(s, p).iloc[0]
    assert r["se_diff"] < 0 and r["r2_vs_single"] == pytest.approx(1 - 0.7**2)
    same = pc.single_vs_panel(p.assign(model="tchin_p1"), p).iloc[0]
    assert same["nll_diff"] == 0 and same["se_diff_hi"] == 0
    with pytest.raises(ValueError, match="same labels"):
        pc.single_vs_panel(s.iloc[:-1], p)
