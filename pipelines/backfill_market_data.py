import argparse
import os
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

from services.data_gateway.market_data_lake.asset_registry import AssetRegistry
from services.data_gateway.market_data_lake.data_quality import validate_raw_rows
from services.data_gateway.market_data_lake.factory import create_database_manager
from services.data_gateway.market_data_lake.schemas import Asset, PipelineRun


def backfill_market_data(
    *,
    start_date: date,
    end_date: date,
    market: str = "all",
    database_url: str | None = None,
    sqlite_path: str | Path = "data/local/market_data.sqlite",
    dry_run: bool = False,
) -> PipelineRun:
    db = create_database_manager(database_url=database_url, sqlite_path=sqlite_path)
    registry = AssetRegistry()
    assets = _select_assets(registry.assets, market)

    run = PipelineRun(
        run_id=f"manual-backfill-{start_date.isoformat()}-{end_date.isoformat()}-{uuid.uuid4().hex[:8]}",
        pipeline_name="market_data_backfill",
        batch_name="manual_backfill",
        run_date=end_date,
        started_at=datetime.now(timezone.utc),
        github_run_id=os.getenv("GITHUB_RUN_ID"),
    )

    if dry_run:
        run.finished_at = datetime.now(timezone.utc)
        run.status = "skipped"
        run.message = f"Dry run: {len(assets)} assets selected for {start_date} to {end_date}."
        return run

    from services.data_gateway.market_data_lake.providers.free_history_provider import (
        FreeHistoricalPriceProvider,
    )

    provider = FreeHistoricalPriceProvider()
    db.initialize_schema()
    registry.initialize(db)
    db.record_pipeline_run(run)

    try:
        rows = provider.fetch_history(assets, start_date, end_date)
        checks = validate_raw_rows(rows, run.run_id, end_date)
        has_failures = any(c.status == "fail" for c in checks)
        row_count = db.upsert_raw_market_data(rows)
        db.record_data_quality_checks(checks)
        run.finished_at = datetime.now(timezone.utc)
        run.status = "failed" if has_failures else "success"
        run.row_count = row_count
        run.message = f"Backfilled {row_count} raw rows for {len(assets)} assets."
        db.record_pipeline_run(run)
        return run
    except Exception as exc:
        run.finished_at = datetime.now(timezone.utc)
        run.status = "failed"
        run.message = str(exc)
        db.record_pipeline_run(run)
        raise


def _select_assets(assets: list[Asset], market: str) -> list[Asset]:
    if market == "all":
        return assets
    market_upper = market.upper()
    return [asset for asset in assets if asset.market == market_upper]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Backfill free historical daily market data.")
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--market", default="all", choices=["all", "KR", "US", "GLOBAL", "MACRO"])
    parser.add_argument("--database-url", default=os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL"))
    parser.add_argument("--sqlite-path", default="data/local/market_data.sqlite")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    run = backfill_market_data(
        start_date=args.start,
        end_date=args.end,
        market=args.market,
        database_url=args.database_url,
        sqlite_path=args.sqlite_path,
        dry_run=args.dry_run,
    )
    print(f"{run.status}: {run.message}")


if __name__ == "__main__":
    main()
