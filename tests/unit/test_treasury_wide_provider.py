from datetime import date
from unittest.mock import MagicMock

from services.data_gateway.market_data_lake.market_data_catalog import market_data_columns
from services.data_gateway.market_data_lake.providers import treasury_wide_provider
from services.data_gateway.market_data_lake.providers.treasury_wide_provider import TreasuryWideProvider

CSV = (
    "Date,1 Mo,2 Yr,10 Yr\n"
    "02/03/2020,1.5,1.40,1.55\n"
    "01/06/2020,1.5,,1.80\n"
    "01/02/2020,1.5,1.58,1.88\n"
    "12/31/2019,1.5,1.57,1.92\n"
)


def test_treasury_parse(monkeypatch):
    resp = MagicMock(text=CSV)
    resp.raise_for_status = MagicMock()
    get = MagicMock(return_value=resp)
    monkeypatch.setattr(treasury_wide_provider.httpx, "get", get)
    cols = [c for c in market_data_columns() if c.primary_provider == "treasury"]
    assert {c.column_name for c in cols} == {"rate_us_2y_ust", "rate_us_10y_ust"}

    points, missing = TreasuryWideProvider().fetch(cols, date(2020, 1, 1), date(2020, 1, 31))

    assert get.call_args[0][0] == (
        "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
        "daily-treasury-rates.csv/2020/all?type=daily_treasury_yield_curve"
        "&field_tdr_date_value=2020&page&_format=csv"
    )
    got = sorted((p.column_name, p.trade_date, p.value) for p in points)
    assert got == [
        ("rate_us_10y_ust", date(2020, 1, 2), 1.88),
        ("rate_us_10y_ust", date(2020, 1, 6), 1.80),
        ("rate_us_2y_ust", date(2020, 1, 2), 1.58),
    ]  # blank skipped, out-of-range dates filtered
    assert all(isinstance(p.value, float) and p.source == "treasury" for p in points)
    assert missing == []
