from datetime import date
from unittest.mock import MagicMock

from services.data_gateway.market_data_lake.market_data_catalog import market_data_columns
from services.data_gateway.market_data_lake.providers import fred_wide_provider
from services.data_gateway.market_data_lake.providers.fred_wide_provider import FredWideProvider

CSV = "DATE,DGS2\n2020-01-02,1.58\n2020-01-03,.\n2020-01-06,1.60\n2020-02-01,1.0\n"


def test_fred_parse(monkeypatch):
    resp = MagicMock(text=CSV)
    resp.raise_for_status = MagicMock()
    get = MagicMock(return_value=resp)
    monkeypatch.setattr(fred_wide_provider.httpx, "get", get)
    cols = [c for c in market_data_columns() if c.column_name == "rate_us_2y_fred"]

    points = FredWideProvider().fetch(cols, date(2020, 1, 1), date(2020, 1, 31))

    assert get.call_args[0][0] == "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2"
    assert [(p.trade_date, p.value) for p in points] == [
        (date(2020, 1, 2), 1.58),
        (date(2020, 1, 6), 1.60),
    ]
    assert all(isinstance(p.value, float) and p.column_name == "rate_us_2y_fred" for p in points)
    assert points[0].source == "fred"
