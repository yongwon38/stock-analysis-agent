from datetime import date

from pipelines import backfill_wide_market_data as cli


def test_main_default_database_url_comes_from_env(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql://example/none")
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    seen = {}

    def fake_backfill(**kwargs):
        seen.update(kwargs)

        class Run:
            status = "skipped"
            message = "ok"

        return Run()

    monkeypatch.setattr(cli, "backfill_wide_market_data", fake_backfill)
    cli.main(["--start", "2020-01-01", "--end", "2020-01-02", "--dry-run"])
    assert seen["database_url"] == "postgresql://example/none"
    assert seen["start_date"] == date(2020, 1, 1)


def test_main_calls_load_dotenv_before_reading_env(monkeypatch):
    monkeypatch.delenv("SUPABASE_DB_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    def fake_load(*a, **k):
        monkeypatch.setenv("SUPABASE_DB_URL", "postgresql://from-dotenv/none")

    monkeypatch.setattr(cli, "load_dotenv", fake_load)
    seen = {}

    class Run:
        status = "skipped"
        message = "ok"

    monkeypatch.setattr(cli, "backfill_wide_market_data", lambda **kw: seen.update(kw) or Run())
    cli.main(["--start", "2020-01-01", "--end", "2020-01-02", "--dry-run"])
    assert seen["database_url"] == "postgresql://from-dotenv/none"
