from abc import ABC, abstractmethod
from datetime import date

from services.data_gateway.market_data_lake.daily_market_schemas import (
    MarketDataColumn,
    MarketDataMissing,
    MarketDataPoint,
)


class WideMarketDataProvider(ABC):
    @property
    @abstractmethod
    def source_name(self) -> str: ...

    @abstractmethod
    def fetch(
        self,
        columns: list[MarketDataColumn],
        start_date: date,
        end_date: date,
    ) -> tuple[list[MarketDataPoint], list[MarketDataMissing]]: ...

