"""Panel table: identical definitions to the Samsung snapshot, past-only universe.

# REQ: SPEC-§1.2-07, PAPER-§2.2-05, SPEC-§9-05, SPEC-§1-03
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.tchin.data import panel_dataset as pds

H = (1, 5, 20, 60, 120)
SNAP, RAW = Path("data/clean/s0_v4/dataset.parquet"), Path("data/raw/panel_v1/prices/005930.parquet")


@pytest.mark.skipif(not (SNAP.exists() and RAW.exists()), reason="local data only")
def test_samsung_from_the_panel_equals_the_snapshot():
    snap = pd.read_parquet(SNAP).set_index("trade_date").loc[:"2024-12-18"]
    f = pd.read_parquet(RAW)
    o = pds.own_features(f.set_index("trade_date"), snap.index, snap["index_kospi_close__ret"], pd.DatetimeIndex([]), H)
    own = [c for c in snap.columns if c.startswith("kr_005930")]
    assert len(own) == 29 and set(own) <= set(o.columns)
    differ = o["origin_traded"] != snap["origin_traded"]  # four days on which this source has no row
    assert list(differ[differ].index.strftime("%Y-%m-%d")) == ["2017-09-22", "2017-12-20", "2022-01-03", "2022-05-09"]
    near = differ.rolling(251, min_periods=1).max().astype(bool)  # windows that contain such a day
    same = snap["origin_traded"] & ~near
    assert same.sum() > 4500
    pd.testing.assert_frame_equal(o.loc[same, own], snap.loc[same, own], check_dtype=False, check_freq=False,
                                  check_names=False)
    for h in H:  # the snapshot labels of the last h days end inside P; the panel never has them
        ok = same & ~differ.shift(-h, fill_value=False)
        ok.iloc[-h:] = False
        pd.testing.assert_series_equal(o.loc[ok, f"y_h{h}"], snap.loc[ok, f"y_h{h}"], check_freq=False)
        assert o[f"y_h{h}"].iloc[-h:].isna().all()


def _prices(n, seed=0):
    days = pd.bdate_range("2010-01-04", periods=n)
    c = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n)))
    return pd.DataFrame({"open": c * 0.99, "high": c * 1.01, "low": c * 0.98, "close": c, "volume": 1000.0 + np.arange(n)},
                        index=days)


def test_an_error_day_blanks_the_return_and_the_labels_that_span_it():
    p = _prices(200)
    p.iloc[100:, :4] /= 100
    k = pd.Series(0.0, index=p.index)
    o = pds.own_features(p, p.index, k, p.index[[100]], (1, 5))
    r = o["kr_005930_close__ret"]
    assert np.isnan(r.iloc[100]) and o["kr_005930_close__ret__mask"].iloc[100] == 1 and r.abs().max() < 0.1
    assert o["kr_005930__rv20"].max() < 0.05
    assert np.flatnonzero(o["y_h5"].isna())[:5].tolist() == [95, 96, 97, 98, 99]


def test_ranks_use_past_days_only_and_keep_stocks_that_die_later():
    days = pd.bdate_range("2010-01-04", "2012-12-31")
    v = pd.DataFrame({"005930": 1.0, "A": 5.0, "B": 3.0, "C": 2.0}, index=days)
    v.loc["2012-03-01":, "A"] = np.nan          # delisted in 2012
    hold = pd.Series({"005930": False, "A": False, "B": True, "C": False})
    r = pds.yearly_ranks(v, hold)
    r12 = r[r.year == 2012].set_index("symbol")
    assert r12["rank"].to_dict() == {"A": 1, "B": 2, "C": 3, "005930": 4}
    assert r12["rank_train"].drop("B").to_dict() == {"A": 2, "C": 3, "005930": 0} and np.isnan(r12.loc["B", "rank_train"])
    v2 = v.copy()
    v2.loc["2012-01-02":] = 99.0                # the future of the ranking day changes nothing
    pd.testing.assert_frame_equal(pds.yearly_ranks(v2, hold), r)


def test_traded_value_inflated_by_a_later_reduction_is_undone():
    days = pd.bdate_range("2001-01-02", periods=400)
    vol = pd.Series(1000.0, index=days)
    vol.iloc[200:215], vol.iloc[215:] = 0, 100.0     # halt, then a tenth of the shares
    f = pds.restated_factor(vol, days)
    assert (f.iloc[:200] == 10).all() and (f.iloc[215:] == 1).all()
    vol.iloc[215:] = 900.0                           # an ordinary halt changes nothing
    assert (pds.restated_factor(vol, days) == 1).all()
    assert (pds.restated_factor(vol.drop(days[200:215]), days) == 1).all()


def _traded(n, source):
    days = pd.bdate_range("2010-01-04", periods=n)
    return days, pd.DataFrame({"trade_date": days, "close": 100.0, "volume": 1000.0, "source": source})


def test_a_stock_does_not_count_before_its_kospi_listing():
    days, f = _traded(600, "yahoo")
    v = pds.ranking_value(f, days, str(days[400].date()))
    assert v.iloc[:400].isna().all() and (v.iloc[400:] == 100_000).all()
    assert pds.ranking_value(f, days, None).notna().all()


def test_only_the_source_with_unadjusted_volumes_is_corrected():
    for source, before in (("naver", 10_000), ("yahoo", 100_000)):
        days, f = _traded(600, source)
        f.loc[300:, "volume"] = 100.0
        f = f.drop(index=range(290, 300)).reset_index(drop=True)  # a halt, then a tenth of the volume
        v = pds.ranking_value(f, days, None)
        assert v.iloc[100] == pytest.approx(before) and v.iloc[500] == pytest.approx(10_000)
