import sys
import os
from datetime import date
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

load_dotenv(encoding="utf-8-sig")

app = typer.Typer(help="Stock analysis agent — generates structured equity research reports.")
pipeline_app = typer.Typer(help="Run local ML market data pipeline commands.")
app.add_typer(pipeline_app, name="pipeline")
console = Console()


def _write(text: str) -> None:
    """Write UTF-8 text to stdout without Rich or Windows console API."""
    sys.stdout.buffer.write(text.encode("utf-8"))
    sys.stdout.buffer.flush()


@app.command()
def analyze(
    ticker: Annotated[str, typer.Argument(help="Stock ticker (e.g. 005930, AAPL)")],
    market: Annotated[str, typer.Option("--market", "-m", help="KR or US")] = "US",
    no_save: Annotated[bool, typer.Option("--no-save", help="Print report without saving")] = False,
    mock: Annotated[bool, typer.Option("--mock", help="Use mock data -- no API keys required")] = False,
) -> None:
    market = market.upper()
    if market not in ("KR", "US"):
        _write("[ERROR] --market must be KR or US\n")
        raise typer.Exit(1)

    if mock:
        from pipelines.mock_pipeline import run_mock_analysis
        _write(f"Analyzing {ticker} ({market}) with mock data...\n")
        report = run_mock_analysis(ticker, market)  # type: ignore[arg-type]
        from services.report_service.renderer import render
        _write(render(report, "markdown") + "\n")
        for w in report.warnings:
            _write(f"[Warning] {w}\n")
    else:
        from config.settings import Settings
        from pipelines.analysis_pipeline import run_analysis
        try:
            settings = Settings()  # type: ignore[call-arg]
        except Exception as exc:
            console.print(f"[red]Configuration error: {exc}[/red]")
            console.print("Copy .env.example to .env and fill in your API keys, or use --mock.")
            raise typer.Exit(1)
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
            task = progress.add_task(f"Analyzing {ticker} ({market})...", total=None)
            report = run_analysis(ticker, market, settings, save_report=not no_save)  # type: ignore[arg-type]
            progress.update(task, description="Done!")
        if no_save:
            from services.report_service.renderer import render
            _write(render(report, settings.report_format) + "\n")
        else:
            console.print(f"[green]Report saved:[/green] {settings.report_output_dir}/{ticker}_*.{settings.report_format[:2]}")
        for w in report.warnings:
            console.print(f"[yellow]Warning:[/yellow] {w}")


@pipeline_app.command("init-db")
def init_db(
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="SQLite DB path for local market data pipeline."),
    ] = Path("data/local/market_data.sqlite"),
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Postgres/Supabase URL. Defaults to SUPABASE_DB_URL."),
    ] = None,
) -> None:
    from services.data_gateway.market_data_lake.asset_registry import AssetRegistry
    from services.data_gateway.market_data_lake.factory import create_database_manager

    resolved_url = database_url or os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL")
    db = create_database_manager(database_url=resolved_url, sqlite_path=db_path)
    db.initialize_schema()
    count = AssetRegistry().initialize(db)
    target = "Supabase/Postgres" if resolved_url else f"SQLite at {db_path}"
    _write(f"Initialized {target} market data DB with {count} assets.\n")


@pipeline_app.command("run-market-data")
def run_market_data(
    batch: Annotated[str, typer.Option("--batch", help="morning or afternoon")],
    run_date: Annotated[str, typer.Option("--date", help="Batch date, YYYY-MM-DD")],
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="SQLite DB path for local market data pipeline."),
    ] = Path("data/local/market_data.sqlite"),
) -> None:
    from pipelines.run_market_data_batch import run_market_data_batch

    run = run_market_data_batch(batch, date.fromisoformat(run_date), db_path)
    _write(f"{run.status}: {run.message}\n")


@pipeline_app.command("run-scheduled")
def run_scheduled(
    batch: Annotated[str, typer.Option("--batch", help="morning, afternoon, or all")],
    run_date: Annotated[str, typer.Option("--date", help="Batch date, YYYY-MM-DD")],
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="SQLite DB path for local market data pipeline."),
    ] = Path("data/local/market_data.sqlite"),
) -> None:
    from pipelines.run_scheduled_pipeline import run_scheduled_pipeline

    runs = run_scheduled_pipeline(batch, date.fromisoformat(run_date), db_path)
    for run in runs:
        _write(f"{run.batch_name}: {run.status}: {run.message}\n")


@pipeline_app.command("backfill")
def backfill(
    start: Annotated[str, typer.Option("--start", help="Start date, YYYY-MM-DD")],
    end: Annotated[str, typer.Option("--end", help="End date, YYYY-MM-DD")],
    market: Annotated[str, typer.Option("--market", help="all, KR, US, GLOBAL, or MACRO")] = "all",
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="SQLite fallback path if no database URL is provided."),
    ] = Path("data/local/market_data.sqlite"),
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Postgres/Supabase URL. Defaults to SUPABASE_DB_URL."),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Estimate selected assets without writing.")] = False,
) -> None:
    from pipelines.backfill_market_data import backfill_market_data

    resolved_url = database_url or os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL")
    run = backfill_market_data(
        start_date=date.fromisoformat(start),
        end_date=date.fromisoformat(end),
        market=market,
        database_url=resolved_url,
        sqlite_path=db_path,
        dry_run=dry_run,
    )
    _write(f"{run.status}: {run.message}\n")


@pipeline_app.command("init-wide-market-db")
def init_wide_market_db(
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="SQLite fallback path if no database URL is provided."),
    ] = Path("data/local/market_data.sqlite"),
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Postgres/Supabase URL. Defaults to SUPABASE_DB_URL."),
    ] = None,
    local: Annotated[bool, typer.Option("--local", help="Ignore env DB URL and use SQLite.")] = False,
) -> None:
    from pipelines.backfill_wide_market_data import init_wide_market_db

    resolved_url = None if local else database_url or os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL")
    count = init_wide_market_db(database_url=resolved_url, sqlite_path=db_path)
    target = "Supabase/Postgres" if resolved_url else f"SQLite at {db_path}"
    _write(f"Initialized wide market DB on {target} with {count} columns.\n")


@pipeline_app.command("plan-wide-market-data")
def plan_wide_market_data(
    scope: Annotated[str, typer.Option("--scope", help="all, kr_stocks, us_stocks, indexes, fx, commodities, rates, sentiment, risk")] = "all",
) -> None:
    from pipelines.backfill_wide_market_data import plan_wide_market_data

    columns = plan_wide_market_data(scope)
    for column in columns:
        _write(
            f"{column['column_name']}\t{column['display_name_ko']}\t"
            f"{column['category']}\t{column.get('primary_provider')}\n"
        )


@pipeline_app.command("backfill-wide-market-data")
def backfill_wide_market_data(
    start: Annotated[str, typer.Option("--start", help="Start date, YYYY-MM-DD")],
    end: Annotated[str, typer.Option("--end", help="End date, YYYY-MM-DD")],
    scope: Annotated[str, typer.Option("--scope", help="all, kr_stocks, us_stocks, indexes, fx, commodities, rates, sentiment, risk")] = "all",
    provider: Annotated[str, typer.Option("--provider", help="mock, pykrx, or yfinance")] = "mock",
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="SQLite fallback path if no database URL is provided."),
    ] = Path("data/local/market_data.sqlite"),
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Postgres/Supabase URL. Defaults to SUPABASE_DB_URL."),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show selected scope without writing.")] = False,
    local: Annotated[bool, typer.Option("--local", help="Ignore env DB URL and use SQLite.")] = False,
) -> None:
    from pipelines.backfill_wide_market_data import backfill_wide_market_data

    resolved_url = None if local else database_url or os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL")
    run = backfill_wide_market_data(
        start_date=date.fromisoformat(start),
        end_date=date.fromisoformat(end),
        scope=scope,
        provider_name=provider,
        database_url=resolved_url,
        sqlite_path=db_path,
        dry_run=dry_run,
    )
    _write(f"{run.status}: {run.message}\n")


@pipeline_app.command("run-daily-wide-market-data")
def run_daily_wide_market_data(
    days: Annotated[int, typer.Option("--days", help="Lookback days from the KST run date.")] = 7,
    run_date: Annotated[
        str | None,
        typer.Option("--run-date", help="KST run date, YYYY-MM-DD. Defaults to today in Asia/Seoul."),
    ] = None,
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="SQLite fallback path if no database URL is provided."),
    ] = Path("data/local/market_data.sqlite"),
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Postgres/Supabase URL. Defaults to SUPABASE_DB_URL."),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show planned runs without writing.")] = False,
    local: Annotated[bool, typer.Option("--local", help="Ignore env DB URL and use SQLite.")] = False,
) -> None:
    from pipelines.run_daily_wide_market_data import run_daily_wide_market_data

    resolved_url = None if local else database_url or os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL")
    result = run_daily_wide_market_data(
        days=days,
        run_date=date.fromisoformat(run_date) if run_date else None,
        database_url=resolved_url,
        sqlite_path=db_path,
        dry_run=dry_run,
    )
    _write(
        f"{result.status}: {result.start_date}..{result.end_date} "
        f"stored={result.point_count} missing={result.missing_count}\n"
    )
    for run in result.runs:
        _write(
            f"{run.provider}\t{run.scope}\t{run.status}\t"
            f"points={run.point_count}\tmissing={run.missing_count}\n"
        )
    if result.failures:
        _write("failures:\n")
        for failure in result.failures:
            _write(f"- {failure}\n")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
