import argparse
import os
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

from services.data_gateway.market_data_lake.daily_market_schemas import (
    MarketDataIngestionRun,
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
PROVIDERS = ["mock", "pykrx", "yfinance", "kis_night_futures"]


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
        points, missing = provider.fetch(columns, start_date, end_date)
        point_count = db.upsert_points(points)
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


def _provider(provider_name: str):
    if provider_name == "mock":
        return MockWideMarketDataProvider()
    if provider_name == "pykrx":
        return PyKRXWideMarketDataProvider()
    if provider_name == "yfinance":
        return YFinanceWideMarketDataProvider()
    if provider_name == "kis_night_futures":
        return KISNightFuturesProvider()
    raise ValueError(f"Unsupported provider: {provider_name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Wide-format market data backfill.")
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--scope", default="all", choices=SCOPES)
    parser.add_argument("--provider", default="mock", choices=PROVIDERS)
    parser.add_argument("--database-url", default=os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL"))
    parser.add_argument("--sqlite-path", default="data/local/market_data.sqlite")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    run = backfill_wide_market_data(
        start_date=args.start,
        end_date=args.end,
        scope=args.scope,
        provider_name=args.provider,
        database_url=args.database_url,
        sqlite_path=args.sqlite_path,
        dry_run=args.dry_run,
    )
    print(f"{run.status}: {run.message}")


if __name__ == "__main__":
    main()
