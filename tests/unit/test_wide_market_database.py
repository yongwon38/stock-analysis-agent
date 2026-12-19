import sqlite3
from datetime import date

from services.data_gateway.market_data_lake.daily_market_schemas import MarketDataPoint
from services.data_gateway.market_data_lake.market_data_catalog import columns_for_scope
from services.data_gateway.market_data_lake.wide_market_database import (
    WideMarketSQLiteDatabase,
    pivot_points,
)


def test_pivot_points_creates_one_row_per_date():
    points = [
        MarketDataPoint(trade_date=date(2026, 1, 2), column_name="us_nvda_close", value=100, source="mock"),
        MarketDataPoint(trade_date=date(2026, 1, 2), column_name="us_nvda_volume", value=200, source="mock"),
        MarketDataPoint(trade_date=date(2026, 1, 3), column_name="us_nvda_close", value=101, source="mock"),
    ]

    rows = pivot_points(points)

    assert set(rows) == {date(2026, 1, 2), date(2026, 1, 3)}
    assert rows[date(2026, 1, 2)]["us_nvda_close"] == 100
    assert rows[date(2026, 1, 2)]["us_nvda_volume"] == 200


def test_wide_schema_and_upsert_are_idempotent(tmp_path):
    db_path = tmp_path / "wide.sqlite"
    columns = [c for c in columns_for_scope("us_stocks") if c.column_name in {"us_nvda_close", "us_nvda_volume"}]
    db = WideMarketSQLiteDatabase(db_path)
    db.initialize_schema(columns)

    points = [
        MarketDataPoint(trade_date=date(2026, 1, 2), column_name="us_nvda_close", value=100, source="mock"),
        MarketDataPoint(trade_date=date(2026, 1, 2), column_name="us_nvda_volume", value=200, source="mock"),
    ]
    assert db.upsert_points(points) == 2
    assert db.upsert_points(points) == 2

    with sqlite3.connect(db_path) as conn:
        row_count = conn.execute("select count(*) from market_data_daily_wide").fetchone()[0]
        row = conn.execute(
            "select us_nvda_close, us_nvda_volume from market_data_daily_wide where trade_date = ?",
            ("2026-01-02",),
        ).fetchone()
        map_count = conn.execute("select count(*) from market_data_column_map").fetchone()[0]

    assert row_count == 1
    assert row == (100.0, 200.0)
    assert map_count == 2

