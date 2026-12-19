from services.data_gateway.market_data_lake.factory import create_database_manager
from services.data_gateway.market_data_lake.postgres_database import PostgresDatabaseManager
from services.data_gateway.market_data_lake.sqlite_database import SQLiteDatabaseManager


def test_factory_uses_sqlite_without_database_url(tmp_path):
    db = create_database_manager(sqlite_path=tmp_path / "local.sqlite")

    assert isinstance(db, SQLiteDatabaseManager)


def test_factory_uses_postgres_when_database_url_is_present():
    db = create_database_manager(database_url="postgresql://user:pass@example.com:5432/postgres")

    assert isinstance(db, PostgresDatabaseManager)

