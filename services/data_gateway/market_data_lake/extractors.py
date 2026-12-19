from datetime import date

from services.data_gateway.market_data_lake.asset_registry import AssetRegistry
from services.data_gateway.market_data_lake.providers.base import BaseMarketDataProvider
from services.data_gateway.market_data_lake.schemas import RawMarketDataRow


class MarketDataExtractor:
    def __init__(self, registry: AssetRegistry, provider: BaseMarketDataProvider) -> None:
        self._registry = registry
        self._provider = provider

    def fetch_batch(self, batch_name: str, run_date: date) -> list[RawMarketDataRow]:
        assets = self._registry.active_for_batch(batch_name)
        return self._provider.fetch(assets, run_date, batch_name)

