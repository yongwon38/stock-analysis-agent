from datetime import date, datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator


MarketCategory = Literal[
    "stock_price",
    "stock_flow",
    "index",
    "future",
    "fx",
    "commodity",
    "rate",
    "sentiment",
    "risk",
]


class MarketDataColumn(BaseModel):
    column_name: str
    display_name_ko: str
    display_name_en: str
    category: MarketCategory
    asset_id: str | None = None
    ticker: str | None = None
    market: str | None = None
    field_name: str
    provider_symbol: str | None = None
    primary_provider: str
    is_active: bool = True

    @field_validator("column_name")
    @classmethod
    def column_name_must_be_safe(cls, value: str) -> str:
        if not value.replace("_", "").isalnum() or value[0].isdigit():
            raise ValueError(f"Unsafe SQL column name: {value}")
        return value.lower()


class MarketDataPoint(BaseModel):
    trade_date: date
    column_name: str
    value: float
    source: str
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class MarketDataMissing(BaseModel):
    trade_date: date
    column_name: str
    reason: Literal["not_listed", "holiday", "provider_empty", "api_error", "rate_limited"]
    provider: str
    message: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class MarketDataIngestionRun(BaseModel):
    run_id: str
    provider: str
    scope: str
    start_date: date
    end_date: date
    status: Literal["success", "failed", "partial_success", "skipped"]
    date_count: int = 0
    point_count: int = 0
    missing_count: int = 0
    message: str = ""
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
