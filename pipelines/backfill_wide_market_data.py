import argparse
import os
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

from services.data_gateway.market_data_lake.daily_market_schemas import (
    MarketDataIngestionRun,
    MarketDataMissing,
    MarketDataPoint,
)
from services.data_gateway.market_data_lake.providers.fred_wide_provider import (
    FredWideProvider,
)
from services.data_gateway.market_data_lake.market_data_catalog import columns_for_scope
from services.data_gateway.market_data_lake.providers.mock_wide_provider import (
    MockWideMarketDataProvider,
)
from services.data_gateway.market_data_lake.providers.kis_night_futures_provider import (
    KISNightFuturesProvider,
)
from services.data_gateway.market_data_lake.providers.pykrx_wide_provider import (
    PyKRXWideMarketDataProvider,
)
from services.data_gateway.market_data_lake.providers.yfinance_wide_provider import (
    YFinanceWideMarketDataProvider,
)
from services.data_gateway.market_data_lake.wide_market_database import (
    create_wide_market_database,
)


SCOPES = ["all", "kr_stocks", "us_stocks", "indexes", "futures", "fx", "commodities", "rates", "sentiment", "risk"]
PROVIDERS = ["mock", "pykrx", "yfinance", "kis_night_futures", "fred"]


def init_wide_market_db(
    *,
    database_url: str | None = None,
    sqlite_path: str | Path = "data/local/market_data.sqlite",
) -> int:
    columns = columns_for_scope("all")
    db = create_wide_market_database(database_url, sqlite_path)
    db.initialize_schema(columns)
    return len(columns)


def plan_wide_market_data(scope: str = "all") -> list[dict]:
    return [column.model_dump(mode="json") for column in columns_for_scope(scope)]


def backfill_wide_market_data(
    *,
    start_date: date,
    end_date: date,
    scope: str = "all",
    provider_name: str = "mock",
    database_url: str | None = None,
    sqlite_path: str | Path = "data/local/market_data.sqlite",
    dry_run: bool = False,
    fill_nulls_only: bool = False,
) -> MarketDataIngestionRun:
    if provider_name not in PROVIDERS:
        raise ValueError(f"Unsupported provider: {provider_name}")
    columns = columns_for_scope(scope)
    db = create_wide_market_database(database_url, sqlite_path)
    run = MarketDataIngestionRun(
        run_id=f"wide-{provider_name}-{scope}-{uuid.uuid4().hex[:8]}",
        provider=provider_name,
        scope=scope,
        start_date=start_date,
        end_date=end_date,
        status="skipped",
        message=f"Selected {len(columns)} columns.",
    )
    if dry_run:
        run.finished_at = datetime.now(timezone.utc)
        return run

    provider = _provider(provider_name)
    db.initialize_schema(columns_for_scope("all"))
    db.record_run(run)
    try:
        if provider_name == "fred":
            points, missing = _fetch_fred(provider, columns, start_date, end_date)
        else:
            points, missing = provider.fetch(columns, start_date, end_date)
        point_count = db.upsert_points(points, fill_nulls_only=fill_nulls_only)
        if provider_name == "fred" and any(c.column_name == SPREAD_COLUMN for c in columns):
            # Derive from STORED values (after the 2Y write) so the row stays consistent
            # even when fill_nulls_only kept a pre-existing 2Y cell.
            ten = db.read_column("rate_us_10y", start_date, end_date)
            two = db.read_column("rate_us_2y_fred", start_date, end_date)
            spread = compute_spread_points(ten, two)
            point_count += db.upsert_points(spread, fill_nulls_only=fill_nulls_only)
            points = [*points, *spread]
        missing_count = db.record_missing(missing)
        run.status = "success" if point_count else "partial_success"
        if not point_count and missing_count:
            run.status = "failed"
        run.date_count = len({point.trade_date for point in points})
        run.point_count = point_count
        run.missing_count = missing_count
        run.message = f"Stored {point_count} points and {missing_count} missing records."
        run.finished_at = datetime.now(timezone.utc)
        db.record_run(run)
        return run
    except Exception as exc:
        run.status = "failed"
        run.message = str(exc)
        run.finished_at = datetime.now(timezone.utc)
        db.record_run(run)
        raise


SPREAD_COLUMN = "rate_us_2y_10y_spread_fred"


def compute_spread_points(
    ten_year: dict[date, float], two_year: dict[date, float]
) -> list[MarketDataPoint]:
    """rate_us_10y - rate_us_2y_fred, only on dates where both exist (no forward fill)."""
    return [
        MarketDataPoint(
            trade_date=d,
            column_name=SPREAD_COLUMN,
            value=ten_year[d] - two_year[d],
            source="derived",
        )
        for d in sorted(set(ten_year) & set(two_year))
    ]


def _fetch_fred(provider, columns, start_date: date, end_date: date):
    points: list[MarketDataPoint] = []
    missing: list[MarketDataMissing] = []
    for column in columns:
        if column.primary_provider != "fred" or not column.provider_symbol:
            continue
        try:
            fetched = provider.fetch([column], start_date, end_date)
        except (httpx.HTTPError, ValueError) as exc:  # network error or bad CSV date/float
            missing.append(
                MarketDataMissing(
                    trade_date=start_date,
                    column_name=column.column_name,
                    reason="api_error",
                    provider="fred",
                    message=str(exc),
                )
            )
            continue
        if not fetched:
            missing.append(
                MarketDataMissing(
                    trade_date=start_date,
                    column_name=column.column_name,
                    reason="provider_empty",
                    provider="fred",
                    message=f"No FRED rows in range for {column.provider_symbol}.",
                )
            )
        points.extend(fetched)
    return points, missing


def _provider(provider_name: str):
    if provider_name == "mock":
        return MockWideMarketDataProvider()
    if provider_name == "pykrx":
        return PyKRXWideMarketDataProvider()
    if provider_name == "yfinance":
        return YFinanceWideMarketDataProvider()
    if provider_name == "kis_night_futures":
        return KISNightFuturesProvider()
    if provider_name == "fred":
        return FredWideProvider()
    raise ValueError(f"Unsupported provider: {provider_name}")


def main(argv: list[str] | None = None) -> None:
    load_dotenv(override=False)
    parser = argparse.ArgumentParser(description="Wide-format market data backfill.")
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--scope", default="all", choices=SCOPES)
    parser.add_argument("--provider", default="mock", choices=PROVIDERS)
    parser.add_argument("--database-url", default=os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL"))
    parser.add_argument("--sqlite-path", default="data/local/market_data.sqlite")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fill-nulls-only", action="store_true", help="Only write cells that are currently NULL.")
    args = parser.parse_args(argv)

    run = backfill_wide_market_data(
        start_date=args.start,
        end_date=args.end,
        scope=args.scope,
        provider_name=args.provider,
        database_url=args.database_url,
        sqlite_path=args.sqlite_path,
        dry_run=args.dry_run,
        fill_nulls_only=args.fill_nulls_only,
    )
    print(f"{run.status}: {run.message}")


if __name__ == "__main__":
    main()
