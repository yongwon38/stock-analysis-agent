from services.data_gateway.market_data_lake.market_data_catalog import columns_for_scope, market_data_columns


def test_catalog_contains_explicit_approved_data_points():
    columns = {column.column_name: column for column in market_data_columns()}

    required = [
        "kr_005930_close",
        "kr_005930_volume",
        "kr_005930_foreign_net_buy",
        "kr_005930_institution_net_buy",
        "kr_005930_pension_net_buy",
        "us_nvda_close",
        "us_nvda_volume",
        "index_kospi_close",
        "futures_kospi200_night_open",
        "futures_kospi200_night_high",
        "futures_kospi200_night_low",
        "futures_kospi200_night_close",
        "futures_kospi200_night_volume",
        "index_sp500_close",
        "fx_usd_krw_close",
        "commodity_wti_close",
        "rate_us_10y",
        "sentiment_fear_greed_index",
        "risk_sp500_volatility_20d",
    ]

    for column_name in required:
        assert column_name in columns


def test_catalog_uses_ascii_safe_column_names():
    for column in market_data_columns():
        assert column.column_name == column.column_name.lower()
        assert column.column_name.replace("_", "").isalnum()
        assert not column.column_name[0].isdigit()


def test_scope_filters_are_explicit():
    assert all(column.market == "KR" for column in columns_for_scope("kr_stocks"))
    assert all(column.market == "US" for column in columns_for_scope("us_stocks"))
    assert all(column.category == "fx" for column in columns_for_scope("fx"))
    assert all(column.category == "future" for column in columns_for_scope("futures"))


def test_catalog_does_not_route_collection_to_kis():
    assert all(column.primary_provider != "kis" for column in market_data_columns())
    kr_columns = columns_for_scope("kr_stocks")
    assert {column.primary_provider for column in kr_columns} == {"pykrx", "yfinance"}
    assert all(column.primary_provider == "yfinance" for column in kr_columns if column.category == "stock_price")
    assert all(column.primary_provider == "pykrx" for column in kr_columns if column.category == "stock_flow")
