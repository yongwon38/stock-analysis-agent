import sqlite3
from datetime import date

from pipelines.run_market_data_batch import run_market_data_batch
from pipelines.run_scheduled_pipeline import run_scheduled_pipeline


def test_morning_batch_stores_mock_raw_data_without_network(tmp_path):
    db_path = tmp_path / "market_data.sqlite"

    run = run_market_data_batch("morning", date(2026, 1, 5), db_path)

    with sqlite3.connect(db_path) as conn:
        raw_count = conn.execute("SELECT COUNT(*) FROM raw_market_data").fetchone()[0]
        run_count = conn.execute("SELECT COUNT(*) FROM pipeline_runs").fetchone()[0]
        quality_count = conn.execute("SELECT COUNT(*) FROM data_quality_checks").fetchone()[0]
        markets = {
            row[0]
            for row in conn.execute(
                """
                SELECT DISTINCT a.market
                FROM raw_market_data r
                JOIN asset_master a ON a.asset_id = r.asset_id
                """
            ).fetchall()
        }

    assert run.status == "success"
    assert raw_count == run.row_count
    assert run_count == 1
    assert quality_count >= 3
    assert markets.issubset({"US", "GLOBAL", "MACRO"})


def test_scheduled_all_runs_morning_and_afternoon(tmp_path):
    db_path = tmp_path / "market_data.sqlite"

    runs = run_scheduled_pipeline("all", date(2026, 1, 5), db_path)

    with sqlite3.connect(db_path) as conn:
        batches = {
            row[0]
            for row in conn.execute("SELECT DISTINCT batch_name FROM raw_market_data").fetchall()
        }

    assert [run.batch_name for run in runs] == ["morning", "afternoon"]
    assert batches == {"morning", "afternoon"}

