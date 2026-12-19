from abc import ABC, abstractmethod
from datetime import date

from services.data_gateway.market_data_lake.schemas import Asset, RawMarketDataRow


class BaseMarketDataProvider(ABC):
    @property
    @abstractmethod
    def source_name(self) -> str: ...

    @abstractmethod
    def fetch(self, assets: list[Asset], run_date: date, batch_name: str) -> list[RawMarketDataRow]: ...

