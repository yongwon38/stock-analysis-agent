import argparse
import os
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

from services.data_gateway.market_data_lake.asset_registry import AssetRegistry
from services.data_gateway.market_data_lake.data_quality import validate_raw_rows
from services.data_gateway.market_data_lake.extractors import MarketDataExtractor
from services.data_gateway.market_data_lake.providers.mock_provider import MockMarketDataProvider
from services.data_gateway.market_data_lake.schemas import PipelineRun
from services.data_gateway.market_data_lake.sqlite_database import SQLiteDatabaseManager


DEFAULT_DB_PATH = Path("data/local/market_data.sqlite")


def run_market_data_batch(
    batch_name: str,
    run_date: date,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> PipelineRun:
    if batch_name not in {"morning", "afternoon"}:
        raise ValueError("--batch must be morning or afternoon")

    db = SQLiteDatabaseManager(db_path)
    db.initialize_schema()

    registry = AssetRegistry()
    registry.initialize(db)
    extractor = MarketDataExtractor(registry, MockMarketDataProvider())

    run = PipelineRun(
        run_id=f"{batch_name}-{run_date.isoformat()}-{uuid.uuid4().hex[:8]}",
        pipeline_name="market_data_batch",
        batch_name=batch_name,  # type: ignore[arg-type]
        run_date=run_date,
        started_at=datetime.now(timezone.utc),
        github_run_id=os.getenv("GITHUB_RUN_ID"),
    )
    db.record_pipeline_run(run)

    try:
        rows = extractor.fetch_batch(batch_name, run_date)
        checks = validate_raw_rows(rows, run.run_id, run_date)
        has_failures = any(c.status == "fail" for c in checks)
        row_count = db.upsert_raw_market_data(rows)
        db.record_data_quality_checks(checks)
        run.finished_at = datetime.now(timezone.utc)
        run.status = "failed" if has_failures else "success"
        run.row_count = row_count
        run.message = f"{batch_name} batch processed {row_count} raw rows."
        db.record_pipeline_run(run)
        return run
    except Exception as exc:
        run.finished_at = datetime.now(timezone.utc)
        run.status = "failed"
        run.message = str(exc)
        db.record_pipeline_run(run)
        raise


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run market data batch with mock provider.")
    parser.add_argument("--batch", required=True, choices=["morning", "afternoon"])
    parser.add_argument("--date", required=True, type=date.fromisoformat)
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args(argv)

    run = run_market_data_batch(args.batch, args.date, args.db_path)
    print(f"{run.status}: {run.message}")


if __name__ == "__main__":
    main()
