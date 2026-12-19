import csv
import io
from datetime import date, datetime

import httpx

from services.data_gateway.market_data_lake.daily_market_schemas import (
    MarketDataColumn,
    MarketDataMissing,
    MarketDataPoint,
)

TREASURY_CSV_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)


class TreasuryWideProvider:
    """US Treasury Daily Treasury Par Yield Curve Rates (official yearly CSV, no key)."""

    source_name = "treasury"

    def fetch(
        self,
        columns: list[MarketDataColumn],
        start: date,
        end: date,
    ) -> tuple[list[MarketDataPoint], list[MarketDataMissing]]:
        wanted = [c for c in columns if c.primary_provider == self.source_name and c.provider_symbol]
        points: list[MarketDataPoint] = []
        missing: list[MarketDataMissing] = []
        if not wanted:
            return points, missing
        for year in range(start.year, end.year + 1):
            try:
                response = httpx.get(TREASURY_CSV_URL.format(year=year), timeout=60.0)
                response.raise_for_status()
                year_points = _parse_csv(response.text, wanted, start, end)
            except (httpx.HTTPError, ValueError) as exc:
                # One failing year must not stop the others.
                for column in wanted:
                    missing.append(
                        MarketDataMissing(
                            trade_date=max(start, date(year, 1, 1)),
                            column_name=column.column_name,
                            reason="api_error",
                            provider=self.source_name,
                            message=f"Treasury CSV {year}: {exc}",
                        )
                    )
                continue
            points.extend(year_points)
        errored = {m.column_name for m in missing}
        have = {p.column_name for p in points}
        for column in wanted:
            if column.column_name not in have and column.column_name not in errored:
                missing.append(
                    MarketDataMissing(
                        trade_date=start,
                        column_name=column.column_name,
                        reason="provider_empty",
                        provider=self.source_name,
                        message=f"No Treasury rows in range for {column.provider_symbol}.",
                    )
                )
        return points, missing


def _parse_csv(
    text: str, columns: list[MarketDataColumn], start: date, end: date
) -> list[MarketDataPoint]:
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    points: list[MarketDataPoint] = []
    for row in reader:
        raw_date = (row.get("Date") or "").strip()
        if not raw_date:
            continue
        trade_date = datetime.strptime(raw_date, "%m/%d/%Y").date()
        if not (start <= trade_date <= end):
            continue
        for column in columns:
            raw = (row.get(column.provider_symbol or "") or "").strip()
            if raw in {"", "N/A"}:
                continue
            points.append(
                MarketDataPoint(
                    trade_date=trade_date,
                    column_name=column.column_name,
                    value=float(raw),
                    source="treasury",
                )
            )
    return points
