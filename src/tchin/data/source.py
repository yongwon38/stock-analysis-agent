"""Read-only access to the Supabase wide market table.

Only SELECT statements are issued and the connection is opened read-only; the snapshot builder never
writes to the database. The connection URL is supplied by the caller (from the environment) and is
never logged or included in error messages.
"""
from __future__ import annotations

import re

import pandas as pd

WIDE_TABLE = "market_data_daily_wide"
_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")


class SourceUnavailable(RuntimeError):
    """The data source could not be reached or read."""


def read_wide_table(database_url: str, columns: list[str]) -> pd.DataFrame:
    """Return ``columns`` of the wide table indexed by ``trade_date`` (tz-naive, ascending).

    Columns that do not exist in the table are omitted from the result (the caller records them).
    """
    for col in columns:
        if not _IDENT.match(col):
            raise ValueError(f"unsafe column name: {col!r}")
    try:
        import psycopg
        from psycopg import sql
    except ImportError as exc:  # pragma: no cover - environment issue
        raise SourceUnavailable("psycopg is not installed") from exc
    try:
        with psycopg.connect(database_url, prepare_threshold=None, connect_timeout=30) as conn:
            conn.read_only = True
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = %s AND table_schema = ANY(current_schemas(false))",
                    (WIDE_TABLE,),
                )
                existing = {r[0] for r in cur.fetchall()}
                wanted = [c for c in columns if c in existing]
                query = sql.SQL("SELECT trade_date, {cols} FROM {table} ORDER BY trade_date").format(
                    cols=sql.SQL(", ").join(sql.Identifier(c) for c in wanted),
                    table=sql.Identifier(WIDE_TABLE),
                )
                cur.execute(query)
                rows = cur.fetchall()
    except psycopg.Error as exc:
        raise SourceUnavailable(f"database read failed: {type(exc).__name__}") from None
    frame = pd.DataFrame(rows, columns=["trade_date", *wanted])
    index = pd.DatetimeIndex(pd.to_datetime(frame.pop("trade_date")), name="trade_date")
    frame.index = index.astype("datetime64[ns]")
    return frame.astype("float64")
