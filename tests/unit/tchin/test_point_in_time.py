import pandas as pd
import pytest

from services.data_gateway.market_data_lake.market_data_catalog import market_data_columns
from src.tchin.data.point_in_time import AvailabilityRule, load_contract, load_max_ages

NO_RULE = [
    "rate_us_2y",          # mislabeled ^IRX
    "rate_us_2y_10y_spread",  # derived from the mislabeled column
    "risk_vix_close",      # duplicate of index_vix_close
]


def test_every_contract_key_exists_in_catalog():
    catalog = {c.column_name for c in market_data_columns()}
    contract = load_contract()
    missing = sorted(set(contract) - catalog)
    assert missing == []


def test_contract_rules_are_enum_values():
    assert all(isinstance(r, AvailabilityRule) for r in load_contract().values())


def test_excluded_columns_have_no_rule():
    contract = load_contract()
    for col in NO_RULE:
        assert col not in contract
    for col in contract:
        assert "net_buy" not in col  # investor flows excluded in S0 (DEVIATIONS)
        assert not col.endswith("_fred")


@pytest.mark.parametrize("col,rule", [
    ("us_amd_close", "US_PREV_SESSION"), ("us_soxx_volume", "US_PREV_SESSION"),
    ("us_smh_close", "US_PREV_SESSION"), ("us_soxl_close", "US_PREV_SESSION"),
    ("us_spy_close", "US_PREV_SESSION"), ("us_qqq_volume", "US_PREV_SESSION"),
    ("rate_us_2y_ust", "UST_LAG2"), ("rate_us_10y_ust", "UST_LAG2"),
    ("rate_us_2y_10y_spread_ust", "UST_LAG2"),
    ("kr_005930_open", "KR_SAME_DAY"), ("kr_005930_high", "KR_SAME_DAY"),
    ("kr_005930_low", "KR_SAME_DAY"), ("kr_005930_close", "KR_SAME_DAY"),
    ("kr_005930_volume", "KR_SAME_DAY"), ("kr_000660_close", "KR_SAME_DAY"),
    ("kr_000660_volume", "KR_SAME_DAY"),
    ("futures_kospi200_night_close", "KR_NIGHT_PREV"),
    ("fx_usd_krw_close", "GLOBAL_LAG1"), ("fx_dxy_close", "GLOBAL_LAG1"),
    ("commodity_wti_close", "GLOBAL_LAG1"),
    ("rate_kr_3y", "KR_SAME_DAY"), ("sentiment_fear_greed_index", "US_PREV_SESSION"),
    ("index_vix_close", "US_PREV_SESSION"), ("index_kospi200_close", "KR_SAME_DAY"),
])
def test_contract_rule_values(col, rule):
    assert load_contract()[col] is AvailabilityRule[rule]


def test_max_ages_are_known_columns_with_positive_int():
    contract = load_contract()
    for col, age in load_max_ages().items():
        assert col in contract
        assert isinstance(age, int) and age > 0


def test_us_holiday_age_definition_documented():
    from src.tchin.data import point_in_time
    assert "__age" in (point_in_time.__doc__ or "")
