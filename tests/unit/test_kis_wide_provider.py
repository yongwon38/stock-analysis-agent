from datetime import date

import pytest

from services.data_gateway.market_data_lake.daily_market_schemas import MarketDataColumn
from services.data_gateway.market_data_lake.providers import kis_wide_provider
from services.data_gateway.market_data_lake.providers.kis_wide_provider import KISWideMarketDataProvider


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def _column(column_name: str, ticker: str, field_name: str) -> MarketDataColumn:
    return MarketDataColumn(
        column_name=column_name,
        display_name_ko=column_name,
        display_name_en=column_name,
        category="stock_price",
        asset_id=f"KR_{ticker}",
        ticker=ticker,
        market="KR",
        field_name=field_name,
        provider_symbol=ticker,
        primary_provider="kis",
    )


def test_kis_provider_maps_domestic_daily_chart_to_close_and_volume(monkeypatch):
    calls = []

    monkeypatch.setenv("APP_KEY", "test-app-key")
    monkeypatch.setenv("APP_SECRET", "test-app-secret")

    def fake_post(url, json, timeout):
        calls.append(("POST", url))
        return _FakeResponse({"access_token": "test-token"})

    def fake_get(url, headers, params, timeout):
        calls.append(("GET", url, params["FID_INPUT_ISCD"]))
        assert "order" not in url.lower()
        assert headers["tr_id"] == "FHKST03010100"
        return _FakeResponse(
            {
                "rt_cd": "0",
                "output2": [
                    {"stck_bsop_date": "20260102", "stck_clpr": "72500", "acml_vol": "12345678"},
                    {"stck_bsop_date": "20260105", "stck_clpr": "73000", "acml_vol": "23456789"},
                ],
            }
        )

    monkeypatch.setattr(kis_wide_provider.requests, "post", fake_post)
    monkeypatch.setattr(kis_wide_provider.requests, "get", fake_get)

    provider = KISWideMarketDataProvider(base_url="https://example.test", throttle_seconds=0)
    points, missing = provider.fetch(
        [
            _column("kr_005930_close", "005930", "close"),
            _column("kr_005930_volume", "005930", "volume"),
        ],
        date(2026, 1, 2),
        date(2026, 1, 5),
    )

    values = {(point.trade_date, point.column_name): point.value for point in points}
    assert values[(date(2026, 1, 2), "kr_005930_close")] == 72500
    assert values[(date(2026, 1, 2), "kr_005930_volume")] == 12345678
    assert values[(date(2026, 1, 5), "kr_005930_close")] == 73000
    assert values[(date(2026, 1, 5), "kr_005930_volume")] == 23456789
    assert missing == []
    assert calls[0][0] == "POST"
    assert all("order" not in str(call).lower() for call in calls)


def test_kis_provider_blocks_order_or_trading_paths():
    provider = KISWideMarketDataProvider(base_url="https://example.test")

    with pytest.raises(RuntimeError, match="blocked"):
        provider._url("/uapi/domestic-stock/v1/trading/order-cash")

