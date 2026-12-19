from collections.abc import Iterable

from services.data_gateway.market_data_lake.database import (
    DatabaseManager,
    asset_values,
    raw_row_values,
)
from services.data_gateway.market_data_lake.schemas import (
    Asset,
    DataQualityCheck,
    PipelineRun,
    RawMarketDataRow,
)


class PostgresDatabaseManager(DatabaseManager):
    """Postgres/Supabase implementation using psycopg.

    The connection URL must come from an environment variable or secret, never code.
    """

    def __init__(self, database_url: str) -> None:
        if not database_url:
            raise ValueError("database_url is required for PostgresDatabaseManager")
        self.database_url = database_url

    def initialize_schema(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(_SCHEMA_SQL)
            conn.commit()

    def upsert_assets(self, assets: Iterable[Asset]) -> int:
        rows = list(assets)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO asset_master (
                        asset_id, ticker, name, market, asset_type, currency, sector,
                        is_active, created_at, updated_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                    ON CONFLICT(asset_id) DO UPDATE SET
                        ticker = EXCLUDED.ticker,
                        name = EXCLUDED.name,
                        market = EXCLUDED.market,
                        asset_type = EXCLUDED.asset_type,
                        currency = EXCLUDED.currency,
                        sector = EXCLUDED.sector,
                        is_active = EXCLUDED.is_active,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    [asset_values(a) for a in rows],
                )
            conn.commit()
        return len(rows)

    def upsert_raw_market_data(self, rows: Iterable[RawMarketDataRow]) -> int:
        items = list(rows)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO raw_market_data (
                        asset_id, data_date, field_name, field_value, source,
                        observed_date, available_at, fetched_at, batch_name, provider_metadata_json
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(asset_id, data_date, field_name, source) DO UPDATE SET
                        field_value = EXCLUDED.field_value,
                        observed_date = EXCLUDED.observed_date,
                        available_at = EXCLUDED.available_at,
                        fetched_at = EXCLUDED.fetched_at,
                        batch_name = EXCLUDED.batch_name,
                        provider_metadata_json = EXCLUDED.provider_metadata_json
                    """,
                    [raw_row_values(r) for r in items],
                )
            conn.commit()
        return len(items)

    def record_pipeline_run(self, run: PipelineRun) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO pipeline_runs (
                        run_id, pipeline_name, batch_name, run_date, started_at,
                        finished_at, status, row_count, message, github_run_id
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(run_id) DO UPDATE SET
                        finished_at = EXCLUDED.finished_at,
                        status = EXCLUDED.status,
                        row_count = EXCLUDED.row_count,
                        message = EXCLUDED.message,
                        github_run_id = EXCLUDED.github_run_id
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
            conn.commit()

    def record_data_quality_checks(self, checks: Iterable[DataQualityCheck]) -> int:
        rows = list(checks)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO data_quality_checks (
                        run_id, check_name, asset_id, as_of_date, status,
                        severity, message, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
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
            conn.commit()
        return len(rows)

    def _connect(self):
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError("Install psycopg to use Supabase/Postgres: pip install 'psycopg[binary]'") from exc
        return psycopg.connect(self.database_url, prepare_threshold=None)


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
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS raw_market_data (
    id BIGSERIAL PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES asset_master(asset_id),
    data_date DATE NOT NULL,
    field_name TEXT NOT NULL,
    field_value DOUBLE PRECISION NOT NULL,
    source TEXT NOT NULL,
    observed_date DATE NOT NULL,
    available_at TIMESTAMPTZ NOT NULL,
    fetched_at TIMESTAMPTZ NOT NULL,
    batch_name TEXT NOT NULL,
    provider_metadata_json TEXT,
    UNIQUE(asset_id, data_date, field_name, source)
);

CREATE INDEX IF NOT EXISTS idx_raw_market_data_asset_date
    ON raw_market_data(asset_id, data_date);

CREATE TABLE IF NOT EXISTS engineered_features (
    id BIGSERIAL PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES asset_master(asset_id),
    as_of_date DATE NOT NULL,
    feature_name TEXT NOT NULL,
    feature_value DOUBLE PRECISION NOT NULL,
    source_version TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(asset_id, as_of_date, feature_name, source_version)
);

CREATE TABLE IF NOT EXISTS model_labels (
    id BIGSERIAL PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES asset_master(asset_id),
    as_of_date DATE NOT NULL,
    horizon_days INTEGER NOT NULL,
    future_return DOUBLE PRECISION,
    excess_return DOUBLE PRECISION,
    target_class INTEGER,
    benchmark_asset_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(asset_id, as_of_date, horizon_days, benchmark_asset_id)
);

CREATE TABLE IF NOT EXISTS model_predictions (
    id BIGSERIAL PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES asset_master(asset_id),
    as_of_date DATE NOT NULL,
    model_version TEXT NOT NULL,
    prediction_horizon TEXT NOT NULL,
    expected_return DOUBLE PRECISION,
    downside_probability DOUBLE PRECISION,
    confidence TEXT NOT NULL,
    top_features_json TEXT,
    data_quality_status TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(asset_id, as_of_date, model_version, prediction_horizon)
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT PRIMARY KEY,
    pipeline_name TEXT NOT NULL,
    batch_name TEXT NOT NULL,
    run_date DATE NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    status TEXT NOT NULL,
    row_count INTEGER NOT NULL DEFAULT 0,
    message TEXT,
    github_run_id TEXT
);

CREATE TABLE IF NOT EXISTS data_quality_checks (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES pipeline_runs(run_id),
    check_name TEXT NOT NULL,
    asset_id TEXT,
    as_of_date DATE NOT NULL,
    status TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""
