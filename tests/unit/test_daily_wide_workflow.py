from pathlib import Path


def test_daily_wide_workflow_uses_secret_and_daily_command():
    workflow = Path(".github/workflows/daily-wide-market-data.yml").read_text(encoding="utf-8")

    assert "secrets.SUPABASE_DB_URL" in workflow
    assert "python -m pipelines.run_daily_wide_market_data" in workflow
    assert "postgresql://" not in workflow
    assert workflow.count("- cron:") == 2
    assert "APP_SECRET" not in workflow


def test_forecast_runs_after_the_market_data_batch():
    workflow = Path(".github/workflows/daily-wide-market-data.yml").read_text(encoding="utf-8")

    batch = workflow.index('run_daily_wide_market_data --days "${DAYS}"')
    assert workflow.index("python -m pipelines.run_daily_forecast") > batch
