from services.data_gateway.market_data_lake.market_data_catalog import market_data_columns

NEW_COLUMNS = [
    "kr_005930_open",
    "kr_005930_high",
    "kr_005930_low",
    "us_mu_close",
    "us_mu_volume",
    "fx_dxy_close",
    "rate_us_2y_fred",
    "rate_us_2y_10y_spread_fred",
]


def test_new_columns_registered():
    names = {c.column_name for c in market_data_columns()}
    for name in NEW_COLUMNS:
        assert name in names


def test_new_column_sources():
    cols = {c.column_name: c for c in market_data_columns()}
    assert cols["fx_dxy_close"].provider_symbol == "DX-Y.NYB"
    assert cols["rate_us_2y_fred"].provider_symbol == "DGS2"
    assert cols["rate_us_2y_fred"].primary_provider == "fred"
    assert cols["rate_us_2y_10y_spread_fred"].primary_provider == "derived"


def test_rate_us_2y_relabelled():
    cols = {c.column_name: c for c in market_data_columns()}
    assert "13주" in cols["rate_us_2y"].display_name_ko
    assert "^IRX" in cols["rate_us_2y"].display_name_ko


def test_yfinance_maps_open_high_low():
    import pandas as pd
    from datetime import date

    from services.data_gateway.market_data_lake.providers.yfinance_wide_provider import _frame_to_points

    cols = [c for c in market_data_columns() if c.column_name in {"kr_005930_open", "kr_005930_high", "kr_005930_low"}]
    df = pd.DataFrame({"Open": [1.0], "High": [3.0], "Low": [0.5], "Close": [2.0]}, index=pd.to_datetime(["2020-01-02"]))
    vals = {p.column_name: p.value for p in _frame_to_points(df, cols, "yfinance")}
    assert vals == {"kr_005930_open": 1.0, "kr_005930_high": 3.0, "kr_005930_low": 0.5}
