"""Saved RA-TCHIN rows in the format of the performance page."""
import numpy as np
import pandas as pd
import pytest

from src.tchin.evaluation import ra_page


def rows(**kw):
    d = dict(model_id=["R0", "R1-sparse"], horizon=5, fold_id=0, origin=pd.Timestamp("2024-01-02"),
             target_end=pd.Timestamp("2024-01-09"), y_true=0.01, mu_calibrated=[0.5, 0.002])
    return pd.DataFrame({**d, **kw})


def test_only_the_shown_stage_with_its_calibrated_mean_and_no_scale():
    out = ra_page.convert(rows(), "2024-12-19")
    assert out[["model", "horizon", "loc", "y"]].values.tolist() == [["ra_tchin_sparse", 5, 0.002, 0.01]]
    assert np.isnan(out["scale"]).all() and np.isnan(out["df"]).all()


def test_locked_targets_and_empty_forecasts_are_refused():
    with pytest.raises(ValueError, match="locked"):
        ra_page.convert(rows(target_end=pd.Timestamp("2024-12-19")), "2024-12-19")
    with pytest.raises(ValueError, match="empty"):
        ra_page.convert(rows(mu_calibrated=np.nan), "2024-12-19")
