import csv
import io
from datetime import date

import httpx

from services.data_gateway.market_data_lake.daily_market_schemas import (
    MarketDataColumn,
    MarketDataPoint,
)

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


class FredWideProvider:
    """FRED public CSV endpoint (no API key). Missing values are marked '.'."""

    source_name = "fred"

    def fetch(
        self,
        columns: list[MarketDataColumn],
        start: date,
        end: date,
    ) -> list[MarketDataPoint]:
        points: list[MarketDataPoint] = []
        for column in columns:
            if column.primary_provider != self.source_name or not column.provider_symbol:
                continue
            response = httpx.get(FRED_CSV_URL.format(series=column.provider_symbol), timeout=30.0)
            response.raise_for_status()
            points.extend(_parse_csv(response.text, column, start, end))
        return points


def _parse_csv(text: str, column: MarketDataColumn, start: date, end: date) -> list[MarketDataPoint]:
    points: list[MarketDataPoint] = []
    reader = csv.reader(io.StringIO(text))
    next(reader, None)  # header: DATE,<SERIES>
    for row in reader:
        if len(row) < 2 or row[1].strip() in {"", "."}:
            continue
        trade_date = date.fromisoformat(row[0].strip())
        if not (start <= trade_date <= end):
            continue
        points.append(
            MarketDataPoint(
                trade_date=trade_date,
                column_name=column.column_name,
                value=float(row[1]),
                source="fred",
            )
        )
    return points
