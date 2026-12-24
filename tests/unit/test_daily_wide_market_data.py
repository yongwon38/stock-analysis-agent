from datetime import date

import pytest

from pipelines.run_daily_wide_market_data import (
    calculate_daily_window,
    run_daily_wide_market_data,
)
from services.data_gateway.market_data_lake.daily_market_schemas import MarketDataIngestionRun


def test_calculate_daily_window_uses_kst_run_date_and_lookback_days():
    start_date, end_date = calculate_daily_window(days=7, run_date=date(2026, 6, 29))

    assert start_date == date(2026, 6, 22)
    assert end_date == date(2026, 6, 29)


def test_calculate_daily_window_rejects_invalid_days():
    with pytest.raises(ValueError, match="days"):
        calculate_daily_window(days=0, run_date=date(2026, 6, 29))


def test_daily_runner_continues_after_task_failure(monkeypatch, tmp_path):
    calls = []

    def fake_init_wide_market_db(database_url=None, sqlite_path=None):
        calls.append(("init", None))
        return 105

    def fake_backfill_wide_market_data(
        *,
        start_date,
        end_date,
        scope,
        provider_name,
        database_url=None,
        sqlite_path=None,
        dry_run=False,
    ):
        calls.append((provider_name, scope))
        if scope == "fx":
            raise RuntimeError("temporary provider failure")
        return MarketDataIngestionRun(
            run_id=f"{provider_name}-{scope}",
            provider=provider_name,
            scope=scope,
            start_date=start_date,
            end_date=end_date,
            status="success",
            point_count=2,
            missing_count=1,
        )

    import pipelines.backfill_wide_market_data as backfill_module

    monkeypatch.setattr(backfill_module, "init_wide_market_db", fake_init_wide_market_db)
    monkeypatch.setattr(backfill_module, "backfill_wide_market_data", fake_backfill_wide_market_data)

    result = run_daily_wide_market_data(
        days=7,
        run_date=date(2026, 6, 29),
        sqlite_path=tmp_path / "daily.sqlite",
        tasks=(("kr_stocks", "yfinance"), ("fx", "yfinance"), ("risk", "yfinance")),
    )

    assert result.status == "partial_success"
    assert result.point_count == 4
    assert result.missing_count == 2
    assert result.failures == ["yfinance:fx: temporary provider failure"]
    assert calls == [
        ("init", None),
        ("yfinance", "kr_stocks"),
        ("yfinance", "fx"),
        ("yfinance", "risk"),
    ]


def test_main_reads_the_settings_file_before_the_database_default(monkeypatch):
    import pipelines.run_daily_wide_market_data as m

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_DB_URL", raising=False)
    monkeypatch.setattr(m, "load_dotenv", lambda *a, **k: monkeypatch.setenv("SUPABASE_DB_URL", "postgres://example"))
    seen = {}

    def fake_run(**kwargs):
        seen.update(kwargs)
        return m.DailyWideMarketDataResult(date(2026, 6, 22), date(2026, 6, 29), [], [])

    monkeypatch.setattr(m, "run_daily_wide_market_data", fake_run)
    m.main([])
    assert seen["database_url"] == "postgres://example"
