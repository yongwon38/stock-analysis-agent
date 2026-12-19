from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

from services.data_gateway.market_data_lake.schemas import (
    Asset,
    DataQualityCheck,
    PipelineRun,
    RawMarketDataRow,
)


class DatabaseManager(ABC):
    """Common DB contract for local SQLite and future Postgres implementations."""

    @abstractmethod
    def initialize_schema(self) -> None: ...

    @abstractmethod
    def upsert_assets(self, assets: Iterable[Asset]) -> int: ...

    @abstractmethod
    def upsert_raw_market_data(self, rows: Iterable[RawMarketDataRow]) -> int: ...

    @abstractmethod
    def record_pipeline_run(self, run: PipelineRun) -> None: ...

    @abstractmethod
    def record_data_quality_checks(self, checks: Iterable[DataQualityCheck]) -> int: ...


def resolve_sqlite_path(db_path: str | Path) -> Path:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def raw_row_values(row: RawMarketDataRow) -> tuple:
    return (
        row.asset_id,
        row.data_date.isoformat(),
        row.field_name,
        row.field_value,
        row.source,
        row.observed_date.isoformat(),
        row.available_at.isoformat(),
        row.fetched_at.isoformat(),
        row.batch_name,
        row.provider_metadata_json,
    )


def asset_values(asset: Asset) -> tuple:
    return (
        asset.asset_id,
        asset.ticker,
        asset.name,
        asset.market,
        asset.asset_type,
        asset.currency,
        asset.sector,
        int(asset.is_active),
    )

