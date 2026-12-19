import sqlite3
from collections.abc import Iterable
from pathlib import Path

from services.data_gateway.market_data_lake.database import DatabaseManager, resolve_sqlite_path
from services.data_gateway.market_data_lake.schemas import (
    Asset,
    DataQualityCheck,
    PipelineRun,
    RawMarketDataRow,
)


class SQLiteDatabaseManager(DatabaseManager):
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = resolve_sqlite_path(db_path)

    def initialize_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def upsert_assets(self, assets: Iterable[Asset]) -> int:
        rows = list(assets)
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO asset_master (
                    asset_id, ticker, name, market, asset_type, currency, sector,
                    is_active, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                ON CONFLICT(asset_id) DO UPDATE SET
                    ticker = excluded.ticker,
                    name = excluded.name,
                    market = excluded.market,
                    asset_type = excluded.asset_type,
                    currency = excluded.currency,
                    sector = excluded.sector,
                    is_active = excluded.is_active,
                    updated_at = CURRENT_TIMESTAMP
                """,
                [
                    (
                        a.asset_id,
                        a.ticker,
                        a.name,
                        a.market,
                        a.asset_type,
                        a.currency,
                        a.sector,
                        int(a.is_active),
                    )
                    for a in rows
                ],
            )
        return len(rows)

    def upsert_raw_market_data(self, rows: Iterable[RawMarketDataRow]) -> int:
        items = list(rows)
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO raw_market_data (
                    asset_id, data_date, field_name, field_value, source,
                    observed_date, available_at, fetched_at, batch_name, provider_metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(asset_id, data_date, field_name, source) DO UPDATE SET
                    field_value = excluded.field_value,
                    observed_date = excluded.observed_date,
                    available_at = excluded.available_at,
                    fetched_at = excluded.fetched_at,
                    batch_name = excluded.batch_name,
                    provider_metadata_json = excluded.provider_metadata_json
                """,
                [
                    (
                        r.asset_id,
                        r.data_date.isoformat(),
                        r.field_name,
                        r.field_value,
                        r.source,
                        r.observed_date.isoformat(),
                        r.available_at.isoformat(),
                        r.fetched_at.isoformat(),
                        r.batch_name,
                        r.provider_metadata_json,
                    )
                    for r in items
                ],
            )
        return len(items)

    def record_pipeline_run(self, run: PipelineRun) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pipeline_runs (
                    run_id, pipeline_name, batch_name, run_date, started_at,
                    finished_at, status, row_count, message, github_run_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    finished_at = excluded.finished_at,
                    status = excluded.status,
                    row_count = excluded.row_count,
                    message = excluded.message,
                    github_run_id = excluded.github_run_id
                """,
                (
                    run.run_id,
                    run.pipeline_name,
                    run.batch_name,
                    run.run_date.isoformat(),
                    run.started_at.isoformat(),
                    run.finished_at.isoformat() if run.finished_at else None,
                    run.status,
                    run.row_count,
                    run.message,
                    run.github_run_id,
                ),
            )

    def record_data_quality_checks(self, checks: Iterable[DataQualityCheck]) -> int:
        rows = list(checks)
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO data_quality_checks (
                    run_id, check_name, asset_id, as_of_date, status,
                    severity, message, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.run_id,
                        c.check_name,
                        c.asset_id,
                        c.as_of_date.isoformat(),
                        c.status,
                        c.severity,
                        c.message,
                        c.created_at.isoformat(),
                    )
                    for c in rows
                ],
            )
        return len(rows)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS asset_master (
    asset_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    name TEXT NOT NULL,
    market TEXT NOT NULL,
    asset_type TEXT NOT NULL,
    currency TEXT NOT NULL,
    sector TEXT,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS raw_market_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id TEXT NOT NULL REFERENCES asset_master(asset_id),
    data_date DATE NOT NULL,
    field_name TEXT NOT NULL,
    field_value REAL NOT NULL,
    source TEXT NOT NULL,
    observed_date DATE NOT NULL,
    available_at TIMESTAMP NOT NULL,
    fetched_at TIMESTAMP NOT NULL,
    batch_name TEXT NOT NULL,
    provider_metadata_json TEXT,
    UNIQUE(asset_id, data_date, field_name, source)
);

CREATE TABLE IF NOT EXISTS engineered_features (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id TEXT NOT NULL REFERENCES asset_master(asset_id),
    as_of_date DATE NOT NULL,
    feature_name TEXT NOT NULL,
    feature_value REAL NOT NULL,
    source_version TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(asset_id, as_of_date, feature_name, source_version)
);

CREATE TABLE IF NOT EXISTS model_labels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id TEXT NOT NULL REFERENCES asset_master(asset_id),
    as_of_date DATE NOT NULL,
    horizon_days INTEGER NOT NULL,
    future_return REAL,
    excess_return REAL,
    target_class INTEGER,
    benchmark_asset_id TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(asset_id, as_of_date, horizon_days, benchmark_asset_id)
);

CREATE TABLE IF NOT EXISTS model_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id TEXT NOT NULL REFERENCES asset_master(asset_id),
    as_of_date DATE NOT NULL,
    model_version TEXT NOT NULL,
    prediction_horizon TEXT NOT NULL,
    expected_return REAL,
    downside_probability REAL,
    confidence TEXT NOT NULL,
    top_features_json TEXT,
    data_quality_status TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(asset_id, as_of_date, model_version, prediction_horizon)
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT PRIMARY KEY,
    pipeline_name TEXT NOT NULL,
    batch_name TEXT NOT NULL,
    run_date DATE NOT NULL,
    started_at TIMESTAMP NOT NULL,
    finished_at TIMESTAMP,
    status TEXT NOT NULL,
    row_count INTEGER NOT NULL DEFAULT 0,
    message TEXT,
    github_run_id TEXT
);

CREATE TABLE IF NOT EXISTS data_quality_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES pipeline_runs(run_id),
    check_name TEXT NOT NULL,
    asset_id TEXT,
    as_of_date DATE NOT NULL,
    status TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

