from datetime import date, timedelta

from services.data_gateway.market_data_lake.daily_market_schemas import (
    MarketDataColumn,
    MarketDataMissing,
    MarketDataPoint,
)
from services.data_gateway.market_data_lake.providers.base_wide_provider import (
    WideMarketDataProvider,
)


class MockWideMarketDataProvider(WideMarketDataProvider):
    @property
    def source_name(self) -> str:
        return "mock"

    def fetch(
        self,
        columns: list[MarketDataColumn],
        start_date: date,
        end_date: date,
    ) -> tuple[list[MarketDataPoint], list[MarketDataMissing]]:
        points: list[MarketDataPoint] = []
        missing: list[MarketDataMissing] = []
        current = start_date
        while current <= end_date:
            if current.weekday() >= 5:
                for column in columns:
                    missing.append(
                        MarketDataMissing(
                            trade_date=current,
                            column_name=column.column_name,
                            reason="holiday",
                            provider=self.source_name,
                            message="Weekend skipped by mock provider.",
                        )
                    )
                current += timedelta(days=1)
                continue
            ordinal = (current - start_date).days + 1
            for index, column in enumerate(columns, start=1):
                points.append(
                    MarketDataPoint(
                        trade_date=current,
                        column_name=column.column_name,
                        value=float(index * 100 + ordinal),
                        source=self.source_name,
                    )
                )
            current += timedelta(days=1)
        return points, missing

