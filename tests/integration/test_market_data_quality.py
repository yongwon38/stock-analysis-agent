import sqlite3
from datetime import date

from pipelines.run_market_data_batch import run_market_data_batch


def test_raw_rows_include_required_metadata(tmp_path):
    db_path = tmp_path / "market_data.sqlite"

    run_market_data_batch("afternoon", date(2026, 1, 5), db_path)

    with sqlite3.connect(db_path) as conn:
        missing = conn.execute(
            """
            SELECT COUNT(*)
            FROM raw_market_data
            WHERE source IS NULL
               OR data_date IS NULL
               OR observed_date IS NULL
               OR available_at IS NULL
               OR fetched_at IS NULL
               OR batch_name IS NULL
            """
        ).fetchone()[0]
        statuses = {
            row[0]
            for row in conn.execute("SELECT DISTINCT status FROM data_quality_checks").fetchall()
        }

    assert missing == 0
    assert statuses == {"pass"}

