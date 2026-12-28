import numpy as np
import pandas as pd

from src.tchin.gl.run_full import true_ranks


def test_held_out_stocks_come_back_and_low_ranks_leave():
    r = pd.DataFrame({"year": [2001] * 5 + [2002] * 3, "symbol": ["a", "005930", "b", "c", "d", "005930", "a", "b"],
                      "rank": [1, 2, 3, 4, 5, 1, 2, 3], "rank_train": [2, 0, np.nan, 3, 4, 0, np.nan, 2]})
    q = true_ranks(r, size=4)
    y = q[q["year"] == 2001].set_index("symbol")["rank_train"]
    assert y.to_dict() == {"a": 2, "005930": 0, "b": 3, "c": 4}
    assert q[q["year"] == 2002].set_index("symbol")["rank_train"].to_dict() == {"005930": 0, "a": 2, "b": 3}


def test_samsung_stays_a_member_below_the_limit():
    r = pd.DataFrame({"year": 2001, "symbol": ["a", "b", "005930"], "rank": [1, 2, 3], "rank_train": [2, 3, 0]})
    assert set(true_ranks(r, size=2)["symbol"]) == {"a", "b", "005930"}
