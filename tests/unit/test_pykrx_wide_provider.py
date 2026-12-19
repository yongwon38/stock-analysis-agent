from datetime import date
from types import SimpleNamespace

import pandas as pd

from services.data_gateway.market_data_lake.daily_market_schemas import MarketDataColumn
from services.data_gateway.market_data_lake.providers.pykrx_wide_provider import (
    PyKRXWideMarketDataProvider,
)


def _column(column_name: str, category: str, symbol: str, field_name: str) -> MarketDataColumn:
    return MarketDataColumn(
        column_name=column_name,
        display_name_ko=column_name,
        display_name_en=column_name,
        category=category,  # type: ignore[arg-type]
        asset_id=f"KR_{symbol}",
        ticker=symbol,
        market="KR",
        field_name=field_name,
        provider_symbol=symbol,
        primary_provider="pykrx",
    )


def test_pykrx_provider_maps_stock_price_flow_and_index(monkeypatch):
    provider = PyKRXWideMarketDataProvider()

    fake_krx = SimpleNamespace(
        get_market_ohlcv_by_date=lambda start, end, symbol: pd.DataFrame(
            {"종가": [72500.0], "거래량": [12345678.0]},
            index=pd.to_datetime(["2026-01-02"]),
        ),
        get_market_trading_value_by_date=lambda start, end, symbol, detail=True: pd.DataFrame(
            {"외국인합계": [1000.0], "기관합계": [-500.0], "연기금 등": [120.0]},
            index=pd.to_datetime(["2026-01-02"]),
        ),
        get_index_ohlcv_by_date=lambda start, end, symbol, name_display=True: pd.DataFrame(
            {"종가": [2940.25]},
            index=pd.to_datetime(["2026-01-02"]),
        ),
    )

    monkeypatch.setitem(__import__("sys").modules, "pykrx.stock", fake_krx)
    monkeypatch.setitem(__import__("sys").modules, "pykrx", SimpleNamespace(stock=fake_krx))

    points, missing = provider.fetch(
        [
            _column("kr_005930_close", "stock_price", "005930", "close"),
            _column("kr_005930_volume", "stock_price", "005930", "volume"),
            _column("kr_005930_foreign_net_buy", "stock_flow", "005930", "foreign_net_buy"),
            _column("kr_005930_institution_net_buy", "stock_flow", "005930", "institution_net_buy"),
            _column("kr_005930_pension_net_buy", "stock_flow", "005930", "pension_net_buy"),
            _column("index_kospi_close", "index", "1001", "close"),
        ],
        date(2026, 1, 2),
        date(2026, 1, 2),
    )

    values = {(point.trade_date, point.column_name): point.value for point in points}
    assert values[(date(2026, 1, 2), "kr_005930_close")] == 72500
    assert values[(date(2026, 1, 2), "kr_005930_volume")] == 12345678
    assert values[(date(2026, 1, 2), "kr_005930_foreign_net_buy")] == 1000
    assert values[(date(2026, 1, 2), "kr_005930_institution_net_buy")] == -500
    assert values[(date(2026, 1, 2), "kr_005930_pension_net_buy")] == 120
    assert values[(date(2026, 1, 2), "index_kospi_close")] == 2940.25
    assert missing == []
