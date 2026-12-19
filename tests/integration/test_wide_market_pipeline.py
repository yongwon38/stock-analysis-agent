import sqlite3
from datetime import date

from pipelines.backfill_wide_market_data import (
    backfill_wide_market_data,
    init_wide_market_db,
    plan_wide_market_data,
)


def test_plan_wide_market_data_returns_reviewable_columns():
    columns = plan_wide_market_data("fx")

    assert {column["column_name"] for column in columns} >= {
        "fx_usd_krw_close",
        "fx_jpy_krw_close",
        "fx_eur_usd_close",
    }


def test_init_wide_market_db_creates_meta_and_wide_columns(tmp_path):
    db_path = tmp_path / "wide.sqlite"

    count = init_wide_market_db(sqlite_path=db_path)

    with sqlite3.connect(db_path) as conn:
        meta_count = conn.execute("select count(*) from market_data_column_map").fetchone()[0]
        columns = {row[1] for row in conn.execute("pragma table_info(market_data_daily_wide)").fetchall()}

    assert count == meta_count
    assert "kr_005930_close" in columns
    assert "futures_kospi200_night_close" in columns
    assert "risk_sp500_volatility_20d" in columns


def test_mock_wide_backfill_records_points_and_missing_without_network(tmp_path):
    db_path = tmp_path / "wide.sqlite"

    run = backfill_wide_market_data(
        start_date=date(2026, 1, 2),
        end_date=date(2026, 1, 4),
        scope="fx",
        provider_name="mock",
        sqlite_path=db_path,
    )

    with sqlite3.connect(db_path) as conn:
        wide_rows = conn.execute("select count(*) from market_data_daily_wide").fetchone()[0]
        missing_rows = conn.execute("select count(*) from market_data_missing").fetchone()[0]
        run_rows = conn.execute("select count(*) from market_data_ingestion_runs").fetchone()[0]

    assert run.status == "success"
    assert wide_rows == 1
    assert missing_rows > 0
    assert run_rows == 1
