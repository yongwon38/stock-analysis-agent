import sqlite3

from services.data_gateway.market_data_lake.asset_registry import AssetRegistry
from services.data_gateway.market_data_lake.sqlite_database import SQLiteDatabaseManager


def test_initialize_schema_creates_mvp_tables(tmp_path):
    db_path = tmp_path / "market_data.sqlite"
    db = SQLiteDatabaseManager(db_path)

    db.initialize_schema()

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }

    assert {
        "asset_master",
        "raw_market_data",
        "engineered_features",
        "model_labels",
        "model_predictions",
        "pipeline_runs",
        "data_quality_checks",
    }.issubset(tables)


def test_asset_registry_initializes_asset_master(tmp_path):
    db_path = tmp_path / "market_data.sqlite"
    db = SQLiteDatabaseManager(db_path)
    db.initialize_schema()

    count = AssetRegistry().initialize(db)

    with sqlite3.connect(db_path) as conn:
        stored = conn.execute("SELECT COUNT(*) FROM asset_master").fetchone()[0]
        samsung = conn.execute(
            "SELECT ticker, market FROM asset_master WHERE asset_id = ?",
            ("KR_005930",),
        ).fetchone()

    assert stored == count
    assert samsung == ("005930", "KR")

