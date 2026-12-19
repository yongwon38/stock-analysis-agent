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
    assert [(p.trade_date, p.column_name) for p in pts] == [(d1, "rate_us_2y_10y_spread_ust")]
    assert abs(pts[0].value - 0.3) < 1e-9


# --- treasury end-to-end (SQLite, httpx mocked) ---
import httpx
import pytest

from pipelines.backfill_wide_market_data import backfill_wide_market_data
from services.data_gateway.market_data_lake.providers import treasury_wide_provider

_CSV = (
    "Date,1 Mo,2 Yr,10 Yr\n"
    "01/07/2020,1.5,1.7,1.9\n"
    "01/06/2020,1.5,1.6,1.8\n"
    "01/03/2020,1.5,,1.8\n"
    "01/02/2020,1.5,1.5,1.9\n"
)
_UST = {"rate_us_2y_ust", "rate_us_10y_ust", "rate_us_2y_10y_spread_ust"}


def _seed(tmp_path):
    path = tmp_path / "e2e.sqlite"
    cols = [c for c in market_data_columns() if c.column_name in _UST]
    db = WideMarketSQLiteDatabase(path)
    db.initialize_schema(cols)
    # pre-existing 2Y at 01/02 must be kept
    db.upsert_points([MarketDataPoint(trade_date=date(2020, 1, 2), column_name="rate_us_2y_ust", value=9.9, source="t")])
    return path, db


def _mock_get(monkeypatch, handler):
    monkeypatch.setattr(treasury_wide_provider.httpx, "get", MagicMock(side_effect=handler))


def _ok(text):
    resp = MagicMock(text=text)
    resp.raise_for_status = MagicMock()
    return resp


def _missing(path):
    with sqlite3.connect(path) as conn:
        return conn.execute("select column_name, reason, provider from market_data_missing").fetchall()


def test_read_column_sqlite(tmp_path):
    _, db = _seed(tmp_path)
    assert db.read_column("rate_us_2y_ust", date(2020, 1, 1), date(2020, 1, 5)) == {date(2020, 1, 2): 9.9}


def test_backfill_treasury_fill_nulls_end_to_end(tmp_path, monkeypatch):
    path, db = _seed(tmp_path)
    _mock_get(monkeypatch, lambda url, **kw: _ok(_CSV))
    backfill_wide_market_data(
        start_date=date(2020, 1, 1), end_date=date(2020, 1, 31), scope="rates",
        provider_name="treasury", sqlite_path=path, fill_nulls_only=True,
    )
    with sqlite3.connect(path) as conn:
        rows = {
            r[0]: r[1:]
            for r in conn.execute(
                "select trade_date, rate_us_2y_ust, rate_us_10y_ust, rate_us_2y_10y_spread_ust from market_data_daily_wide"
            )
        }
    assert rows["2020-01-02"][0] == 9.9  # existing kept
    assert rows["2020-01-02"][1] == 1.9
    assert rows["2020-01-02"][2] == pytest.approx(1.9 - 9.9)  # from STORED values
    assert rows["2020-01-06"] == (1.6, 1.8, pytest.approx(0.2))
    assert rows["2020-01-03"] == (None, 1.8, None)  # blank 2Y skipped, no spread
    assert rows["2020-01-07"][0] == 1.7


def test_treasury_year_error_isolated(tmp_path, monkeypatch):
    path = tmp_path / "y.sqlite"

    def handler(url, **kw):
        if "/2019/" in url:
            raise httpx.ConnectError("boom")
        return _ok("Date,2 Yr,10 Yr\n01/02/2020,1.5,1.9\n")

    _mock_get(monkeypatch, handler)
    backfill_wide_market_data(
        start_date=date(2019, 6, 1), end_date=date(2020, 1, 31), scope="rates",
        provider_name="treasury", sqlite_path=path,
    )
    with sqlite3.connect(path) as conn:
        got = conn.execute("select trade_date, rate_us_2y_ust from market_data_daily_wide").fetchall()
    assert got == [("2020-01-02", 1.5)]
    miss = _missing(path)
    assert ("rate_us_2y_ust", "api_error", "treasury") in miss
    assert ("rate_us_10y_ust", "api_error", "treasury") in miss


def test_treasury_http_403_recorded_not_raised(tmp_path, monkeypatch):
    path = tmp_path / "f.sqlite"
    resp = MagicMock()
    resp.raise_for_status = MagicMock(
        side_effect=httpx.HTTPStatusError("403", request=MagicMock(), response=MagicMock())
    )
    _mock_get(monkeypatch, lambda url, **kw: resp)
    run = backfill_wide_market_data(
        start_date=date(2020, 1, 1), end_date=date(2020, 1, 31), scope="rates",
        provider_name="treasury", sqlite_path=path,
    )
    assert ("rate_us_2y_ust", "api_error", "treasury") in _missing(path)
    assert run.status == "failed"


def test_treasury_empty_recorded_as_missing(tmp_path, monkeypatch):
    path = tmp_path / "m.sqlite"
    _mock_get(monkeypatch, lambda url, **kw: _ok("Date,2 Yr,10 Yr\n01/02/2019,1.0,2.0\n"))
    run = backfill_wide_market_data(
        start_date=date(2020, 1, 1), end_date=date(2020, 1, 31), scope="rates",
        provider_name="treasury", sqlite_path=path,
    )
    assert ("rate_us_2y_ust", "provider_empty", "treasury") in _missing(path)
    assert run.status == "failed"


def test_treasury_parse_error_recorded_as_missing(tmp_path, monkeypatch):
    path = tmp_path / "p.sqlite"
    _mock_get(monkeypatch, lambda url, **kw: _ok("Date,2 Yr,10 Yr\n01/02/2020,abc,1.0\n"))
    backfill_wide_market_data(
        start_date=date(2020, 1, 1), end_date=date(2020, 1, 31), scope="rates",
        provider_name="treasury", sqlite_path=path,
    )
    assert ("rate_us_2y_ust", "api_error", "treasury") in _missing(path)
