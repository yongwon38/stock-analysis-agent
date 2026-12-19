from datetime import date

from pipelines.backfill_market_data import backfill_market_data


def test_backfill_dry_run_does_not_write_or_fetch_network(tmp_path):
    run = backfill_market_data(
        start_date=date(2006, 1, 1),
        end_date=date(2026, 1, 1),
        market="KR",
        sqlite_path=tmp_path / "unused.sqlite",
        dry_run=True,
    )

    assert run.status == "skipped"
    assert "assets selected" in run.message
    assert not (tmp_path / "unused.sqlite").exists()

