import re
import sqlite3
from collections import defaultdict
from collections.abc import Iterable
from datetime import date
from pathlib import Path

from services.data_gateway.market_data_lake.daily_market_schemas import (
    MarketDataColumn,
    MarketDataIngestionRun,
    MarketDataMissing,
    MarketDataPoint,
)
from services.data_gateway.market_data_lake.database import resolve_sqlite_path

_SAFE_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]*$")


class WideMarketSQLiteDatabase:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = resolve_sqlite_path(db_path)

    def initialize_schema(self, columns: Iterable[MarketDataColumn]) -> None:
        cols = list(columns)
        with self._connect() as conn:
            conn.executescript(_BASE_SQLITE_SCHEMA)
            self._upsert_column_map(conn, cols)
            self._ensure_wide_columns(conn, cols, parameter="?")

    def upsert_points(self, points: Iterable[MarketDataPoint], *, fill_nulls_only: bool = False) -> int:
        rows_by_date = pivot_points(points)
        with self._connect() as conn:
            for trade_date, values in rows_by_date.items():
                self._upsert_wide_row(conn, trade_date, values, parameter="?", fill_nulls_only=fill_nulls_only)
        return sum(len(values) for values in rows_by_date.values())

    def read_column(self, column_name: str, start: date, end: date) -> dict[date, float]:
        _validate_identifier(column_name)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT trade_date, {column_name} FROM market_data_daily_wide "
                f"WHERE trade_date BETWEEN ? AND ? AND {column_name} IS NOT NULL",
                (start.isoformat(), end.isoformat()),
            ).fetchall()
        return {date.fromisoformat(str(d)[:10]): float(v) for d, v in rows}

    def record_missing(self, missing: Iterable[MarketDataMissing]) -> int:
        rows = list(missing)
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO market_data_missing (
                    trade_date, column_name, reason, provider, message, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(trade_date, column_name, provider) DO UPDATE SET
                    reason = excluded.reason,
                    message = excluded.message,
                    created_at = excluded.created_at
                """,
                [
                    (
                        item.trade_date.isoformat(),
                        item.column_name,
                        item.reason,
                        item.provider,
                        item.message,
                        item.created_at.isoformat(),
                    )
                    for item in rows
                ],
            )
        return len(rows)

    def record_run(self, run: MarketDataIngestionRun) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO market_data_ingestion_runs (
                    run_id, provider, scope, start_date, end_date, status,
                    date_count, point_count, missing_count, message, started_at, finished_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status = excluded.status,
                    date_count = excluded.date_count,
                    point_count = excluded.point_count,
                    missing_count = excluded.missing_count,
                    message = excluded.message,
                    finished_at = excluded.finished_at
                """,
                (
                    run.run_id,
                    run.provider,
                    run.scope,
                    run.start_date.isoformat(),
                    run.end_date.isoformat(),
                    run.status,
                    run.date_count,
                    run.point_count,
                    run.missing_count,
                    run.message,
                    run.started_at.isoformat(),
                    run.finished_at.isoformat() if run.finished_at else None,
                ),
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _upsert_column_map(self, conn, columns: list[MarketDataColumn]) -> None:
        conn.executemany(
            """
            INSERT INTO market_data_column_map (
                column_name, display_name_ko, display_name_en, category, asset_id,
                ticker, market, field_name, provider_symbol, primary_provider, is_active
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(column_name) DO UPDATE SET
                display_name_ko = excluded.display_name_ko,
                display_name_en = excluded.display_name_en,
                category = excluded.category,
                asset_id = excluded.asset_id,
                ticker = excluded.ticker,
                market = excluded.market,
                field_name = excluded.field_name,
                provider_symbol = excluded.provider_symbol,
                primary_provider = excluded.primary_provider,
                is_active = excluded.is_active
            """,
            [_column_values(c) for c in columns],
        )

    def _ensure_wide_columns(self, conn, columns: list[MarketDataColumn], parameter: str) -> None:
        existing = {row[1] for row in conn.execute("PRAGMA table_info(market_data_daily_wide)").fetchall()}
        for column in columns:
            _validate_identifier(column.column_name)
            if column.column_name not in existing:
                conn.execute(f"ALTER TABLE market_data_daily_wide ADD COLUMN {column.column_name} REAL")

    def _upsert_wide_row(
        self, conn, trade_date: date, values: dict[str, float], parameter: str, fill_nulls_only: bool = False
    ) -> None:
        column_names = sorted(values)
        for column in column_names:
            _validate_identifier(column)
        insert_columns = ["trade_date", *column_names]
        placeholders = ", ".join(["?"] * len(insert_columns))
        if fill_nulls_only:
            assignments = ", ".join(
                [f"{column}=COALESCE(market_data_daily_wide.{column}, excluded.{column})" for column in column_names]
            )
        else:
            assignments = ", ".join([f"{column}=excluded.{column}" for column in column_names])
        sql = f"""
            INSERT INTO market_data_daily_wide ({", ".join(insert_columns)})
            VALUES ({placeholders})
            ON CONFLICT(trade_date) DO UPDATE SET
                {assignments},
                updated_at = CURRENT_TIMESTAMP
        """
        conn.execute(
            sql,
            [trade_date.isoformat(), *[values[column] for column in column_names]],
        )


class WideMarketPostgresDatabase:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def initialize_schema(self, columns: Iterable[MarketDataColumn]) -> None:
        cols = list(columns)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(_BASE_POSTGRES_SCHEMA)
                self._upsert_column_map(cur, cols)
                self._ensure_wide_columns(cur, cols)
            conn.commit()

    def upsert_points(self, points: Iterable[MarketDataPoint], *, fill_nulls_only: bool = False) -> int:
        rows_by_date = pivot_points(points)
        with self._connect() as conn:
            with conn.cursor() as cur:
                for trade_date, values in rows_by_date.items():
                    self._upsert_wide_row(cur, trade_date, values, fill_nulls_only=fill_nulls_only)
            conn.commit()
        return sum(len(values) for values in rows_by_date.values())

    def read_column(self, column_name: str, start: date, end: date) -> dict[date, float]:
        _validate_identifier(column_name)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT trade_date, {column_name} FROM market_data_daily_wide "
                    f"WHERE trade_date BETWEEN %s AND %s AND {column_name} IS NOT NULL",
                    (start, end),
                )
                rows = cur.fetchall()
        return {d: float(v) for d, v in rows}

    def record_missing(self, missing: Iterable[MarketDataMissing]) -> int:
        rows = list(missing)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO market_data_missing (
                        trade_date, column_name, reason, provider, message, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT(trade_date, column_name, provider) DO UPDATE SET
                        reason = EXCLUDED.reason,
                        message = EXCLUDED.message,
                        created_at = EXCLUDED.created_at
                    """,
                    [
                        (
                            item.trade_date.isoformat(),
                            item.column_name,
                            item.reason,
                            item.provider,
                            item.message,
                            item.created_at.isoformat(),
                        )
                        for item in rows
                    ],
                )
            conn.commit()
        return len(rows)

    def record_run(self, run: MarketDataIngestionRun) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO market_data_ingestion_runs (
                        run_id, provider, scope, start_date, end_date, status,
                        date_count, point_count, missing_count, message, started_at, finished_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(run_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        date_count = EXCLUDED.date_count,
                        point_count = EXCLUDED.point_count,
                        missing_count = EXCLUDED.missing_count,
                        message = EXCLUDED.message,
                        finished_at = EXCLUDED.finished_at
                    """,
                    (
                        run.run_id,
                        run.provider,
                        run.scope,
                        run.start_date.isoformat(),
                        run.end_date.isoformat(),
                        run.status,
                        run.date_count,
                        run.point_count,
                        run.missing_count,
                        run.message,
                        run.started_at.isoformat(),
                        run.finished_at.isoformat() if run.finished_at else None,
                    ),
                )
            conn.commit()

    def _connect(self):
        import psycopg

        return psycopg.connect(self.database_url, prepare_threshold=None)

    def _upsert_column_map(self, cur, columns: list[MarketDataColumn]) -> None:
        cur.executemany(
            """
            INSERT INTO market_data_column_map (
                column_name, display_name_ko, display_name_en, category, asset_id,
                ticker, market, field_name, provider_symbol, primary_provider, is_active
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT(column_name) DO UPDATE SET
                display_name_ko = EXCLUDED.display_name_ko,
                display_name_en = EXCLUDED.display_name_en,
                category = EXCLUDED.category,
                asset_id = EXCLUDED.asset_id,
                ticker = EXCLUDED.ticker,
                market = EXCLUDED.market,
                field_name = EXCLUDED.field_name,
                provider_symbol = EXCLUDED.provider_symbol,
                primary_provider = EXCLUDED.primary_provider,
                is_active = EXCLUDED.is_active
            """,
            [_column_values(c) for c in columns],
        )

    def _ensure_wide_columns(self, cur, columns: list[MarketDataColumn]) -> None:
        for column in columns:
            _validate_identifier(column.column_name)
            cur.execute(f"ALTER TABLE market_data_daily_wide ADD COLUMN IF NOT EXISTS {column.column_name} DOUBLE PRECISION")

    def _upsert_wide_row(
        self, cur, trade_date: date, values: dict[str, float], fill_nulls_only: bool = False
    ) -> None:
        column_names = sorted(values)
        for column in column_names:
            _validate_identifier(column)
        insert_columns = ["trade_date", *column_names]
        placeholders = ", ".join(["%s"] * len(insert_columns))
        if fill_nulls_only:
            assignments = ", ".join(
                [f"{column}=COALESCE(market_data_daily_wide.{column}, EXCLUDED.{column})" for column in column_names]
            )
        else:
            assignments = ", ".join([f"{column}=EXCLUDED.{column}" for column in column_names])
        sql = f"""
            INSERT INTO market_data_daily_wide ({", ".join(insert_columns)})
            VALUES ({placeholders})
            ON CONFLICT(trade_date) DO UPDATE SET
                {assignments},
                updated_at = CURRENT_TIMESTAMP
        """
        cur.execute(sql, [trade_date.isoformat(), *[values[column] for column in column_names]])


def create_wide_market_database(database_url: str | None, sqlite_path: str | Path):
    if database_url:
        return WideMarketPostgresDatabase(database_url)
    return WideMarketSQLiteDatabase(sqlite_path)


def pivot_points(points: Iterable[MarketDataPoint]) -> dict[date, dict[str, float]]:
    rows: dict[date, dict[str, float]] = defaultdict(dict)
    for point in points:
        _validate_identifier(point.column_name)
        rows[point.trade_date][point.column_name] = point.value
    return dict(rows)


def _validate_identifier(identifier: str) -> None:
    if not _SAFE_IDENTIFIER.fullmatch(identifier):
        raise ValueError(f"Unsafe SQL identifier: {identifier}")


def _column_values(column: MarketDataColumn) -> tuple:
    return (
        column.column_name,
        column.display_name_ko,
        column.display_name_en,
        column.category,
        column.asset_id,
        column.ticker,
        column.market,
        column.field_name,
        column.provider_symbol,
        column.primary_provider,
        int(column.is_active),
    )


_BASE_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS market_data_daily_wide (
    trade_date DATE PRIMARY KEY,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS market_data_column_map (
    column_name TEXT PRIMARY KEY,
    display_name_ko TEXT NOT NULL,
    display_name_en TEXT NOT NULL,
    category TEXT NOT NULL,
    asset_id TEXT,
    ticker TEXT,
    market TEXT,
    field_name TEXT NOT NULL,
    provider_symbol TEXT,
    primary_provider TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS market_data_ingestion_runs (
    run_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    scope TEXT NOT NULL,
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    status TEXT NOT NULL,
    date_count INTEGER NOT NULL DEFAULT 0,
    point_count INTEGER NOT NULL DEFAULT 0,
    missing_count INTEGER NOT NULL DEFAULT 0,
    message TEXT,
    started_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS market_data_missing (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date DATE NOT NULL,
    column_name TEXT NOT NULL,
    reason TEXT NOT NULL,
    provider TEXT NOT NULL,
    message TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(trade_date, column_name, provider)
);
"""


_BASE_POSTGRES_SCHEMA = """
CREATE TABLE IF NOT EXISTS market_data_daily_wide (
    trade_date DATE PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS market_data_column_map (
    column_name TEXT PRIMARY KEY,
    display_name_ko TEXT NOT NULL,
    display_name_en TEXT NOT NULL,
    category TEXT NOT NULL,
    asset_id TEXT,
    ticker TEXT,
    market TEXT,
    field_name TEXT NOT NULL,
    provider_symbol TEXT,
    primary_provider TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS market_data_ingestion_runs (
    run_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    scope TEXT NOT NULL,
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    status TEXT NOT NULL,
    date_count INTEGER NOT NULL DEFAULT 0,
    point_count INTEGER NOT NULL DEFAULT 0,
    missing_count INTEGER NOT NULL DEFAULT 0,
    message TEXT,
    started_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS market_data_missing (
    id BIGSERIAL PRIMARY KEY,
    trade_date DATE NOT NULL,
    column_name TEXT NOT NULL,
    reason TEXT NOT NULL,
    provider TEXT NOT NULL,
    message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(trade_date, column_name, provider)
);
"""
