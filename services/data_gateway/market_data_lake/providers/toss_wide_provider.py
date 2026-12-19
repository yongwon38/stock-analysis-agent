from datetime import date

from services.data_gateway.market_data_lake.daily_market_schemas import (
    MarketDataColumn,
    MarketDataMissing,
    MarketDataPoint,
)
from services.data_gateway.market_data_lake.providers.base_wide_provider import (
    WideMarketDataProvider,
)


class TossWideMarketDataProvider(WideMarketDataProvider):
    """Toss Securities adapter skeleton.

    Public stock-market data API details must be confirmed before live calls are
    implemented. Until then this provider records explicit missing reasons.
    """

    @property
    def source_name(self) -> str:
        return "toss"

    def fetch(
        self,
        columns: list[MarketDataColumn],
        start_date: date,
        end_date: date,
    ) -> tuple[list[MarketDataPoint], list[MarketDataMissing]]:
        return (
            [],
            [
                MarketDataMissing(
                    trade_date=start_date,
                    column_name=column.column_name,
                    reason="api_error",
                    provider=self.source_name,
                    message="Toss Securities market data API details are not configured.",
                )
                for column in columns
            ],
        )

