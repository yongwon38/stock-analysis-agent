from datetime import date

import pandas as pd

from services.data_gateway.market_data_lake.daily_market_schemas import MarketDataColumn
from services.data_gateway.market_data_lake.providers import yfinance_wide_provider
from services.data_gateway.market_data_lake.providers.yfinance_wide_provider import (
    YFinanceWideMarketDataProvider,
)


def _column(column_name: str, ticker: str, field_name: str) -> MarketDataColumn:
    return MarketDataColumn(
        column_name=column_name,
        display_name_ko=column_name,
        display_name_en=column_name,
        category="stock_price",
        asset_id=f"US_{ticker}",
        ticker=ticker,
        market="US",
        field_name=field_name,
        provider_symbol=ticker,
        primary_provider="yfinance",
    )


def test_yfinance_provider_maps_close_and_volume_without_network(monkeypatch):
    def fake_download(symbol, start, end, auto_adjust, progress, threads):
        assert symbol == "AAPL"
        assert start == date(2026, 1, 2)
        assert end == date(2026, 1, 6)
        return pd.DataFrame(
            {"Close": [190.5, 191.25], "Volume": [1234000, 2345000]},
            index=pd.to_datetime(["2026-01-02", "2026-01-05"]),
        )

    monkeypatch.setattr(yfinance_wide_provider.yf, "download", fake_download)

    provider = YFinanceWideMarketDataProvider()
    points, missing = provider.fetch(
        [
            _column("us_aapl_close", "AAPL", "close"),
            _column("us_aapl_volume", "AAPL", "volume"),
        ],
        date(2026, 1, 2),
        date(2026, 1, 5),
    )

    values = {(point.trade_date, point.column_name): point.value for point in points}
    assert values[(date(2026, 1, 2), "us_aapl_close")] == 190.5
    assert values[(date(2026, 1, 2), "us_aapl_volume")] == 1234000
    assert values[(date(2026, 1, 5), "us_aapl_close")] == 191.25
    assert values[(date(2026, 1, 5), "us_aapl_volume")] == 2345000
    assert missing == []
