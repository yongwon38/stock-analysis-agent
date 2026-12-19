import sqlite3
from datetime import date
from unittest.mock import MagicMock

from services.data_gateway.market_data_lake.daily_market_schemas import MarketDataPoint
from services.data_gateway.market_data_lake.market_data_catalog import market_data_columns
from services.data_gateway.market_data_lake.wide_market_database import (
    WideMarketPostgresDatabase,
    WideMarketSQLiteDatabase,
)
from pipelines.backfill_wide_market_data import compute_spread_points

D = date(2020, 1, 2)


def _pt(col, value):
    return MarketDataPoint(trade_date=D, column_name=col, value=value, source="t")


def _db(tmp_path):
    cols = [c for c in market_data_columns() if c.column_name in {"kr_005930_close", "us_mu_close"}]
    db = WideMarketSQLiteDatabase(tmp_path / "w.sqlite")
    db.initialize_schema(cols)
    return db


def _read(db):
    with sqlite3.connect(db.db_path) as conn:
        return conn.execute("select kr_005930_close, us_mu_close from market_data_daily_wide").fetchone()


def test_fill_nulls_only_keeps_existing_sqlite(tmp_path):
    db = _db(tmp_path)
    db.upsert_points([_pt("kr_005930_close", 100)])
    db.upsert_points([_pt("kr_005930_close", 999), _pt("us_mu_close", 50)], fill_nulls_only=True)
    assert _read(db) == (100, 50)


def test_default_upsert_unchanged(tmp_path):
    db = _db(tmp_path)
    db.upsert_points([_pt("kr_005930_close", 100)])
    db.upsert_points([_pt("kr_005930_close", 999), _pt("us_mu_close", 50)])
    assert _read(db) == (999, 50)


def _pg_sql(fill):
    db = WideMarketPostgresDatabase("postgresql://x")
    cur = MagicMock()
    db._upsert_wide_row(cur, D, {"kr_005930_close": 1.0}, fill_nulls_only=fill)
    return cur.execute.call_args[0][0]


def test_postgres_fill_nulls_sql():
    sql = _pg_sql(True)
    assert (
        "kr_005930_close=COALESCE(market_data_daily_wide.kr_005930_close, EXCLUDED.kr_005930_close)"
        in sql
    )


def test_postgres_default_sql_unchanged():
    sql = _pg_sql(False)
    assert "kr_005930_close=EXCLUDED.kr_005930_close" in sql
    assert "COALESCE" not in sql


def test_spread_only_same_date_no_ffill():
    d1, d2, d3 = date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6)
    ten = {d1: 1.8, d2: 1.9}
    two = {d1: 1.5, d3: 1.6}
    pts = compute_spread_points(ten, two)
    assert [(p.trade_date, p.column_name) for p in pts] == [(d1, "rate_us_2y_10y_spread_fred")]
    assert abs(pts[0].value - 0.3) < 1e-9
