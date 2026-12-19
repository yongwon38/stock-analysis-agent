import argparse
from datetime import date
from pathlib import Path

from pipelines.run_market_data_batch import DEFAULT_DB_PATH, run_market_data_batch
from services.data_gateway.market_data_lake.schemas import PipelineRun


def run_scheduled_pipeline(
    batch_name: str,
    run_date: date,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[PipelineRun]:
    if batch_name == "all":
        return [
            run_market_data_batch("morning", run_date, db_path),
            run_market_data_batch("afternoon", run_date, db_path),
        ]
    if batch_name in {"morning", "afternoon"}:
        return [run_market_data_batch(batch_name, run_date, db_path)]
    raise ValueError("--batch must be morning, afternoon, or all")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Dispatch scheduled ML data pipeline batches.")
    parser.add_argument("--batch", required=True, choices=["morning", "afternoon", "all"])
    parser.add_argument("--date", required=True, type=date.fromisoformat)
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args(argv)

    runs = run_scheduled_pipeline(args.batch, args.date, args.db_path)
    for run in runs:
        print(f"{run.batch_name}: {run.status}: {run.message}")


if __name__ == "__main__":
    main()

