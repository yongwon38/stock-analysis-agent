from pathlib import Path

from services.data_gateway.market_data_lake.database import DatabaseManager
from services.data_gateway.market_data_lake.postgres_database import PostgresDatabaseManager
from services.data_gateway.market_data_lake.sqlite_database import SQLiteDatabaseManager


def create_database_manager(
    *,
    database_url: str | None = None,
    sqlite_path: str | Path = "data/local/market_data.sqlite",
) -> DatabaseManager:
    if database_url:
        return PostgresDatabaseManager(database_url)
    return SQLiteDatabaseManager(sqlite_path)

