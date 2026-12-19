from datetime import date, datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator


BatchName = Literal["morning", "afternoon", "prediction", "weekly_training", "manual_backfill"]
RunStatus = Literal["success", "failed", "partial_success", "skipped"]
QualityStatus = Literal["pass", "warning", "fail"]
Severity = Literal["info", "warning", "critical"]


class Asset(BaseModel):
    asset_id: str
    ticker: str
    name: str
    market: Literal["KR", "US", "GLOBAL", "MACRO"]
    asset_type: Literal["stock", "index", "fx", "rate", "commodity", "sentiment"]
    currency: str
    sector: str | None = None
    is_active: bool = True

    @field_validator("asset_id", "ticker", "name", "market", "asset_type", "currency")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be blank")
        return value


class RawMarketDataRow(BaseModel):
    asset_id: str
    data_date: date
    field_name: str
    field_value: float
    source: str
    observed_date: date
    available_at: datetime
    fetched_at: datetime
    batch_name: BatchName
    provider_metadata_json: str | None = None

    @field_validator("asset_id", "field_name", "source", "batch_name")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be blank")
        return value


class PipelineRun(BaseModel):
    run_id: str
    pipeline_name: str
    batch_name: BatchName
    run_date: date
    started_at: datetime
    finished_at: datetime | None = None
    status: RunStatus = "skipped"
    row_count: int = 0
    message: str = ""
    github_run_id: str | None = None


class DataQualityCheck(BaseModel):
    run_id: str
    check_name: str
    asset_id: str | None = None
    as_of_date: date
    status: QualityStatus
    severity: Severity = "info"
    message: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
