from datetime import date

from services.data_gateway.market_data_lake.daily_market_schemas import MarketDataColumn
from services.data_gateway.market_data_lake.providers import kis_night_futures_provider
from services.data_gateway.market_data_lake.providers.kis_night_futures_provider import (
    KISNightFuturesProvider,
    kospi200_front_contract,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def _columns() -> list[MarketDataColumn]:
    return [
        MarketDataColumn(
            column_name=f"futures_kospi200_night_{field}",
            display_name_ko=field,
            display_name_en=field,
            category="future",
            asset_id="FUTURES_KOSPI200_NIGHT",
            ticker="KOSPI200_FRONT",
            market="KR",
            field_name=field,
            provider_symbol="KOSPI200_FRONT",
            primary_provider="kis_night_futures",
        )
        for field in ("open", "high", "low", "close", "volume")
    ]


def _bar(hour, open_, high, low, close, volume):
    return {
        "stck_bsop_date": "20260710",
        "stck_cntg_hour": hour,
        "futs_oprc": str(open_),
        "futs_hgpr": str(high),
        "futs_lwpr": str(low),
        "futs_prpr": str(close),
        "cntg_vol": str(volume),
    }


def test_provider_aggregates_kis_night_minutes_without_network(monkeypatch):
    monkeypatch.setenv("KIS_APP_KEY", "key")
    monkeypatch.setenv("KIS_APP_SECRET", "secret")
    monkeypatch.delenv("KIS_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("KIS_KOSPI200_FUTURES_SYMBOL", raising=False)

    monkeypatch.setattr(
        kis_night_futures_provider.requests,
        "post",
        lambda *args, **kwargs: FakeResponse({"access_token": "token"}),
    )

    requested_hours = []

    def fake_get(url, headers, params, timeout):
        assert params["FID_INPUT_ISCD"] == "A01609"
        requested_hours.append(params["FID_INPUT_HOUR_1"])
        if params["FID_INPUT_HOUR_1"] == "060000":
            rows = [
                _bar("060000", 349, 351, 348, 350, 40),
                _bar("055900", 348, 350, 347, 349, 30),
                _bar("180100", 341, 343, 340, 342, 20),
            ]
        else:
            rows = [_bar("180000", 340, 342, 339, 341, 10)]
        return FakeResponse({"rt_cd": "0", "output2": rows})

    monkeypatch.setattr(kis_night_futures_provider.requests, "get", fake_get)

    provider = KISNightFuturesProvider(
        base_url="https://example.test", throttle_seconds=0
    )
    points, missing = provider.fetch(_columns(), date(2026, 7, 10), date(2026, 7, 10))

    values = {point.column_name: point.value for point in points}
    assert values == {
        "futures_kospi200_night_open": 340.0,
        "futures_kospi200_night_high": 351.0,
        "futures_kospi200_night_low": 339.0,
        "futures_kospi200_night_close": 350.0,
        "futures_kospi200_night_volume": 100.0,
    }
    assert requested_hours == ["060000", "180000"]
    assert missing == []


def test_provider_reports_missing_credentials_without_network(monkeypatch):
    for name in ("KIS_APP_KEY", "KIS_APPKEY", "KIS_API_KEY", "APP_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("KIS_APP_SECRET", "KIS_APPSECRET", "KIS_API_SECRET", "APP_SECRET"):
        monkeypatch.delenv(name, raising=False)

    provider = KISNightFuturesProvider()
    points, missing = provider.fetch(_columns(), date(2026, 7, 10), date(2026, 7, 10))

    assert points == []
    assert len(missing) == 5
    assert {item.reason for item in missing} == {"api_error"}


def test_front_contract_rolls_after_second_thursday(monkeypatch):
    monkeypatch.delenv("KIS_KOSPI200_FUTURES_SYMBOL", raising=False)

    assert kospi200_front_contract(date(2026, 9, 10)) == "A01609"
    assert kospi200_front_contract(date(2026, 9, 11)) == "A01612"
