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


# --- fred end-to-end (SQLite, httpx mocked) ---
import httpx
import pytest

from pipelines.backfill_wide_market_data import backfill_wide_market_data
from services.data_gateway.market_data_lake.providers import fred_wide_provider

_CSV = "DATE,DGS2\n2020-01-02,1.5\n2020-01-03,.\n2020-01-06,1.6\n2020-01-07,1.7\n"


def _seed(tmp_path):
    path = tmp_path / "e2e.sqlite"
    cols = [c for c in market_data_columns() if c.column_name in {"rate_us_2y_fred", "rate_us_10y", "rate_us_2y_10y_spread_fred"}]
    db = WideMarketSQLiteDatabase(path)
    db.initialize_schema(cols)
    d1, d2, d3 = date(2020, 1, 2), date(2020, 1, 6), date(2020, 1, 3)
    db.upsert_points(
        [
            MarketDataPoint(trade_date=d1, column_name="rate_us_2y_fred", value=9.9, source="t"),
            MarketDataPoint(trade_date=d1, column_name="rate_us_10y", value=2.0, source="t"),
            MarketDataPoint(trade_date=d2, column_name="rate_us_10y", value=2.5, source="t"),
            MarketDataPoint(trade_date=d3, column_name="rate_us_10y", value=2.2, source="t"),
        ]
    )
    return path, db


def test_read_column_sqlite(tmp_path):
    _, db = _seed(tmp_path)
    got = db.read_column("rate_us_10y", date(2020, 1, 1), date(2020, 1, 5))
    assert got == {date(2020, 1, 2): 2.0, date(2020, 1, 3): 2.2}


def test_backfill_fred_fill_nulls_end_to_end(tmp_path, monkeypatch):
    path, db = _seed(tmp_path)
    resp = MagicMock(text=_CSV)
    resp.raise_for_status = MagicMock()
    monkeypatch.setattr(fred_wide_provider.httpx, "get", MagicMock(return_value=resp))

    backfill_wide_market_data(
        start_date=date(2020, 1, 1), end_date=date(2020, 1, 31), scope="rates",
        provider_name="fred", sqlite_path=path, fill_nulls_only=True,
    )

    with sqlite3.connect(path) as conn:
        rows = {
            r[0]: r[1:]
            for r in conn.execute(
                "select trade_date, rate_us_2y_fred, rate_us_2y_10y_spread_fred from market_data_daily_wide"
            )
        }
    assert rows["2020-01-02"][0] == 9.9  # existing kept
    assert rows["2020-01-06"][0] == 1.6  # empty filled
    assert rows["2020-01-07"][0] == 1.7
    assert "2020-01-03" in rows and rows["2020-01-03"] == (None, None)  # "." skipped, no pair
    assert rows["2020-01-02"][1] == pytest.approx(2.0 - 9.9)  # from STORED 10Y and 2Y values
    assert rows["2020-01-06"][1] == pytest.approx(2.5 - 1.6)
    assert rows["2020-01-07"][1] is None  # no 10y that day


def _missing(path):
    with sqlite3.connect(path) as conn:
        return conn.execute("select column_name, reason, provider from market_data_missing").fetchall()


def test_fred_empty_recorded_as_missing(tmp_path, monkeypatch):
    path = tmp_path / "m.sqlite"
    resp = MagicMock(text="DATE,DGS2\n2019-01-02,1.0\n")
    resp.raise_for_status = MagicMock()
    monkeypatch.setattr(fred_wide_provider.httpx, "get", MagicMock(return_value=resp))
    run = backfill_wide_market_data(
        start_date=date(2020, 1, 1), end_date=date(2020, 1, 31), scope="rates",
        provider_name="fred", sqlite_path=path,
    )
    assert ("rate_us_2y_fred", "provider_empty", "fred") in _missing(path)
    assert run.status == "failed"


def test_fred_http_error_recorded_as_missing(tmp_path, monkeypatch):
    path = tmp_path / "e.sqlite"
    monkeypatch.setattr(fred_wide_provider.httpx, "get", MagicMock(side_effect=httpx.ConnectError("boom")))
    backfill_wide_market_data(
        start_date=date(2020, 1, 1), end_date=date(2020, 1, 31), scope="rates",
        provider_name="fred", sqlite_path=path,
    )
    assert ("rate_us_2y_fred", "api_error", "fred") in _missing(path)


def test_fred_parse_error_recorded_as_missing(tmp_path, monkeypatch):
    path = tmp_path / "p.sqlite"
    resp = MagicMock(text="DATE,DGS2\n2020-01-02,abc\n")
    resp.raise_for_status = MagicMock()
    monkeypatch.setattr(fred_wide_provider.httpx, "get", MagicMock(return_value=resp))
    backfill_wide_market_data(
        start_date=date(2020, 1, 1), end_date=date(2020, 1, 31), scope="rates",
        provider_name="fred", sqlite_path=path,
    )
    assert ("rate_us_2y_fred", "api_error", "fred") in _missing(path)
