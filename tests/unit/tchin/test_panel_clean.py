import numpy as np
import pandas as pd

from src.tchin.data import panel_clean as pc


def _f(close, volume=None):
    n = len(close)
    return pd.DataFrame({"trade_date": pd.bdate_range("2010-01-04", periods=n), "close": np.asarray(close, float),
                         "volume": np.full(n, 10.0) if volume is None else volume})


# REQ: SPEC-§1.2-07, PAPER-§2.2-05
def test_only_unexplained_moves_are_errors():
    c = np.full(40, 100.0)
    c[2:] *= 2      # first days
    c[15:] /= 100   # error
    c[25:] *= 3     # after a halt
    c[36:] /= 2     # final trading
    v = np.full(40, 10.0)
    v[24] = 0
    k = pc.classify_moves(_f(c, v), delisted_before_end=True)
    assert k[k != ""].to_dict() == {2: "first_days", 15: "error", 25: "halt", 36: "final_trading"}
    assert pc.classify_moves(_f(c, v), delisted_before_end=False)[36] == "error"


def test_returns_that_span_an_error_are_blank_and_others_unchanged():
    c = pd.Series(100 * 1.01 ** np.arange(20))
    c[10:] /= 100
    err = pd.Series(np.arange(20) == 10)
    for h in (1, 5):
        r = pc.forward_log_return(c, err, h)
        blank = set(range(10 - h, 10)) | set(range(20 - h, 20))
        assert set(np.flatnonzero(r.isna())) == blank
        np.testing.assert_allclose(r.dropna(), h * np.log(1.01))
        assert set(np.flatnonzero(pc.past_log_return(c, err, h).isna())) == set(range(h)) | set(range(10, 10 + h))
