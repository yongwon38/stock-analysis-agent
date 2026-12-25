import numpy as np
import pandas as pd

from src.tchin.data import panel_fill as pl

DAYS = pd.bdate_range("2022-01-03", periods=30)


def _yahoo(hole, scale=1.0, stale=True):
    c = np.linspace(100, 130, 30) * scale
    f = pd.DataFrame({"symbol": "000010", "trade_date": DAYS, "open": c - 1, "high": c + 1, "low": c - 2, "close": c, "adj_close": c,
                      "volume": 1000.0, "dividend": 0.0, "split": 0.0, "source": "yahoo"})
    f["available_at"] = f["trade_date"].dt.tz_localize("Asia/Seoul") + pd.Timedelta(hours=18)
    if stale:
        f.loc[hole, ["open", "high", "low", "close"]] = f["close"][hole - 1]
        f.loc[hole, "volume"] = 0.0
        return f
    return f.drop(index=hole).reset_index(drop=True)


def _naver():
    f = _yahoo(5)[["trade_date", "open", "high", "low", "close", "volume"]].copy()
    c = np.linspace(100, 130, 30)
    return f.assign(open=c - 1, high=c + 1, low=c - 2, close=c, volume=50.0)


def test_fill_scales_the_other_source_and_changes_no_other_row():
    for stale in (True, False):
        y = _yahoo(10, scale=0.5, stale=stale)
        out, seen = pl.fill_stock(y, _naver(), DAYS[[10]])
        assert seen["filled"] == 1 and len(out) == 30
        row = out.iloc[10]
        assert np.isclose(row["close"], _naver()["close"][10] * 0.5) and np.isclose(row["volume"], 1000)
        assert row["available_at"] == DAYS[10].tz_localize("Asia/Seoul") + pd.Timedelta(hours=18)
        keep = y[y["trade_date"] != DAYS[10]].reset_index(drop=True)
        pd.testing.assert_frame_equal(out.drop(index=10).reset_index(drop=True), keep)


def test_fill_refuses_halts_and_unclear_ratios():
    n = _naver()
    n.loc[10, "volume"] = 0.0
    assert pl.fill_stock(_yahoo(10), n, DAYS[[10]])[1]["not_traded"] == 1
    n = _naver()
    n.loc[:10, ["open", "high", "low", "close"]] *= 5  # one source restates a split inside the window
    out, seen = pl.fill_stock(_yahoo(10), n, DAYS[[10]])
    assert seen["ratio_differs"] == 1 and out["volume"][10] == 0


def test_hole_days_ignore_stocks_not_listed_yet():
    t = pd.DataFrame(True, index=DAYS, columns=list(range(20)))
    t.loc[DAYS[:15], list(range(10, 20))] = False  # listed later
    t.loc[DAYS[7], list(range(5))] = False
    assert list(pl.hole_days(t)) == [DAYS[7]]
