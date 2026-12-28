"""Collection of the investor flows with a fake source; KIS is never called."""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from src.tchin.data import panel_flow as pf

DAYS = [(date(2005, 10, 20) + timedelta(days=i)).strftime("%Y%m%d") for i in range(100)]


def source(size=30, fail=0, stop=None):
    asked = []

    def page(symbol, day):
        asked.append(day)
        if len(asked) <= fail:
            return False, []
        old = [d for d in DAYS if d <= day and (stop is None or d >= stop)]
        return True, [{"stck_bsop_date": d, "frgn_ntby_tr_pbmn": "1", "secret": "x"} for d in old[-size:]]

    return page, asked


def test_pages_are_joined_and_cut_at_the_first_day():
    page, asked = source()
    f = pf.fetch("000001", page, last="20060115")
    assert f["stck_bsop_date"].tolist() == [d for d in DAYS if "20051026" <= d <= "20060115"]
    assert list(f.columns) == pf.KEEP and max(asked) == "20060115"


def test_a_failed_answer_is_asked_again():
    page, _ = source(fail=2)
    assert len(pf.fetch("000001", page, last="20060115", pause=0)) == 82
    page, _ = source(fail=99)
    with pytest.raises(RuntimeError):
        pf.fetch("000001", page, last="20060115", pause=0)


def test_a_stock_without_older_days_ends():
    page, _ = source(stop="20060101")
    f = pf.fetch("000001", page, last="20060115")
    assert f["stck_bsop_date"].iloc[0] == "20060101"
    assert pf.fetch("000001", lambda s, d: (True, []), last="20060115").empty


def test_nothing_of_the_locked_period_is_asked_for():
    # REQ: SPEC-§8.1-04
    assert pf.LAST < "20241219"


def test_flow_features_are_one_day_late_and_never_filled():
    # REQ: SPEC-§1.2-02, SPEC-§1.2-05
    import numpy as np
    import pandas as pd

    from src.tchin.gl import run_flow as rf

    dates = pd.bdate_range("2006-01-02", periods=60)
    raw = pd.DataFrame({"stck_bsop_date": dates.strftime("%Y%m%d"), "acml_tr_pbmn": "100000000", "frgn_ntby_tr_pbmn": [str(i) for i in range(60)], "orgn_ntby_tr_pbmn": "-50"})
    x = rf.features(raw, dates, "2005-10-26", 1)
    at = {k: i for i, k in enumerate(rf.FEATURES)}
    assert x[10, at["foreign_net1"]] == pytest.approx(9 / 100) and x[10, at["foreign_net5"]] == pytest.approx(7 / 100)
    assert x[30, at["inst_net20"]] == pytest.approx(-0.5) and x[30, at["foreign_change5"]] == pytest.approx(5 / 100)
    assert np.isnan(x[0]).all() and np.isnan(x[19, at["foreign_net20"]])
    late = raw.assign(frgn_ntby_tr_pbmn=[str(i if i < 30 else 999) for i in range(60)])
    y = rf.features(late, dates, "2005-10-26", 1)
    np.testing.assert_array_equal(x[:31], y[:31])            # the flow of day 30 is first used on day 31
    assert y[31, at["foreign_net1"]] != x[31, at["foreign_net1"]]
    gone = rf.features(raw.drop(index=20), dates, "2005-10-26", 1)
    assert np.isnan(gone[21, at["foreign_net1"]]) and np.isnan(gone[25, at["foreign_net5"]]) and np.isfinite(gone[26, at["foreign_net5"]])
