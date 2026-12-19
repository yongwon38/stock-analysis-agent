import sqlite3
from datetime import date

from pipelines.run_market_data_batch import run_market_data_batch


def test_same_date_batch_is_idempotent_for_raw_data(tmp_path):
    db_path = tmp_path / "market_data.sqlite"
    run_date = date(2026, 1, 5)

    first = run_market_data_batch("afternoon", run_date, db_path)
    second = run_market_data_batch("afternoon", run_date, db_path)

    with sqlite3.connect(db_path) as conn:
        raw_count = conn.execute("SELECT COUNT(*) FROM raw_market_data").fetchone()[0]
        run_count = conn.execute("SELECT COUNT(*) FROM pipeline_runs").fetchone()[0]

    assert first.status == "success"
    assert second.status == "success"
    assert raw_count == first.row_count
    assert second.row_count == first.row_count
    assert run_count == 2

