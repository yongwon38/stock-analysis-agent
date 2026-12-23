import json

import pandas as pd
import pytest

from src.tchin.data import panel_collect as pc


def _raw(dates, tz=None):
    idx = pd.DatetimeIndex(dates, tz=tz)
    return pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": range(1, len(idx) + 1), "Volume": 5}, index=idx)


def _cands():
    live = pd.DataFrame({"Code": ["005930", "005935", "900010", "111110"], "Name": ["삼성전자", "삼성전자우", "코스닥사", "새회사"],
                         "Market": ["KOSPI", "KOSPI", "KOSDAQ", "KOSPI"]})
    desc = pd.DataFrame({"Code": ["005930", "111110"], "ListingDate": ["1975-06-11", "2025-03-01"], "Industry": ["반도체", "기타"]})
    gone = pd.DataFrame({"Symbol": ["000830", "000010", "000020"], "Name": ["삼성물산", "옛회사", "펀드"], "Market": "KOSPI",
                         "SecuGroup": ["주권", "주권", "수익증권"], "Kind": "보통주", "ListingDate": "1980-01-01",
                         "DelistingDate": ["2015-09-15", "1999-05-01", "2010-01-01"], "Reason": "합병", "ToSymbol": None,
                         "Industry": "유통"})
    return pc.build_candidates(live, gone, desc)


# REQ: SPEC-§1.2-07, PAPER-§2.2-05
def test_candidates_keep_delisted_and_drop_the_rest():
    c = _cands()
    assert dict(zip(c.symbol, c.status)) == {"005930": "live", "000830": "delisted"}


# REQ: SPEC-§8.1-04, SPEC-§1.2-01
def test_locked_period_is_cut_and_available_at_is_set():
    f = pc.normalize(_raw(["2024-12-17", "2024-12-18", "2024-12-19", "2025-01-02"], tz="Asia/Seoul"), "005930", "yahoo")
    assert f.trade_date.max() == pd.Timestamp("2024-12-18")
    assert (f.available_at == f.trade_date.dt.tz_localize("Asia/Seoul") + pd.Timedelta(hours=18)).all()


def test_errors_are_retried_but_no_data_is_not(tmp_path):
    calls = []

    def yahoo(s):
        calls.append(s)
        if calls.count(s) == 1:
            raise ValueError("x")
        return _raw(["2024-12-17", "2024-12-18"])

    def naver(s):
        calls.append(s)
        return pd.DataFrame()

    c = _cands()
    f = {"yahoo": yahoo, "naver": naver}
    first = pc.collect(c, tmp_path, f, sleep=lambda s: None).set_index("symbol").result.to_dict()
    assert first == {"005930": "error", "000830": "no_data"}
    second = pc.collect(c, tmp_path, f, sleep=lambda s: None)
    assert second.set_index("symbol").result.to_dict() == {"005930": "ok", "000830": "no_data"}
    assert calls.count("000830") == 1
    m = pc.write_manifest(c, second, tmp_path, tmp_path / "m.json")
    assert m["files"] == 1 and m["rows"] == 2
    # Listed in 1975 but the prices start in 2024: the missing early history is reported.
    assert m["history_starts_late"] == {"live": 1}
    assert json.loads((tmp_path / "m.json").read_text("utf-8"))["result"] == {"delisted/no_data": 1, "live/ok": 1}


def test_a_broken_source_stops_the_run(tmp_path):
    def bad(s):
        raise pc.RateLimited(s)
    with pytest.raises(RuntimeError, match="errors in a row"):
        pc.collect(_cands(), tmp_path, {"yahoo": bad, "naver": bad}, max_failures=2, sleep=lambda s: None)
