"""Append-only forecast tables. New tables only; the market data tables are read, never written.

# REQ: SPEC-§9-06 (model version and data date with every forecast)
"""
from __future__ import annotations

import json

import pandas as pd

DDL = """
create table if not exists model_versions (
  version text primary key, name text not null, fitted_until date not null, code_commit text not null,
  artifact_sha256 text not null, status text not null check (status in ('trial', 'adopted', 'retired')),
  created_at timestamptz not null default now());
create table if not exists forecasts (
  id bigint generated always as identity primary key,
  version text not null references model_versions(version), symbol text not null, as_of_date date not null,
  horizon integer not null check (horizon > 0), base_price double precision not null check (base_price > 0),
  loc double precision not null, scale double precision not null check (scale > 0), df double precision not null,
  prob_up double precision not null check (prob_up between 0 and 1),
  price_median double precision not null, price_low double precision not null, price_high double precision not null,
  opinion text not null check (opinion in ('up', 'down', 'neutral')),
  created_at timestamptz not null default now(), unique (version, symbol, as_of_date, horizon));
create table if not exists forecast_outcomes (
  forecast_id bigint primary key references forecasts(id), target_date date not null,
  realized_return double precision, scored_at timestamptz not null default now());
create table if not exists forecast_runs (
  run_id bigint generated always as identity primary key, version text not null, symbol text not null,
  as_of_date date, status text not null check (status in ('saved', 'exists', 'refused', 'failed')),
  reason text, scored integer not null default 0, summary jsonb, finished_at timestamptz not null default now());
create or replace function forecast_append_only() returns trigger language plpgsql set search_path = '' as
$$ begin raise exception 'forecast records are append-only'; end $$;
"""
LOCKED = ("forecasts", "forecast_outcomes", "forecast_runs")
TABLES = ("model_versions", *LOCKED)


def init(conn) -> None:
    conn.execute(DDL)
    for t in TABLES:
        conn.execute(f"alter table {t} enable row level security")  # no policy: closed to the public REST address
    for t in LOCKED:
        conn.execute(f"create or replace trigger {t}_append_only before update or delete or truncate on {t} "
                     "for each statement execute function forecast_append_only()")


def verify_locked(conn) -> None:
    """Fails unless every change to a saved record is refused. The triggers fire even when no row matches."""
    import psycopg

    for t in LOCKED:
        for q in (f"update {t} set version = version where false" if t != "forecast_outcomes"
                  else f"update {t} set target_date = target_date where false",
                  f"delete from {t} where false", f"truncate {t} cascade"):
            try:
                with conn.transaction(force_rollback=True):
                    conn.execute(q)
            except psycopg.errors.RaiseException:
                continue
            raise RuntimeError(f"not append-only: {q}")


def register(conn, model: dict) -> None:
    conn.execute("insert into model_versions (version, name, fitted_until, code_commit, artifact_sha256, status) "
                 "values (%s, %s, %s, %s, %s, 'trial') on conflict do nothing",
                 (model["version"], model["name"], model["fitted_until"], model["code_commit"], model["sha256"]))
    saved = conn.execute("select artifact_sha256 from model_versions where version = %s", (model["version"],)).fetchone()
    if saved[0] != model["sha256"]:
        raise ValueError("the registered model has a different hash")


def save(conn, version: str, symbol: str, day, rows: list[dict]) -> int:
    """Rows added; 0 when the day was already saved (the first forecast stays)."""
    names = ("horizon", "base_price", "loc", "scale", "df", "prob_up", "price_median", "price_low", "price_high", "opinion")
    n = 0
    for r in rows:
        n += conn.execute(
            f"insert into forecasts (version, symbol, as_of_date, {', '.join(names)}) "
            f"values ({', '.join(['%s'] * (3 + len(names)))}) on conflict do nothing",
            (version, symbol, day, *(r[k] for k in names))).rowcount
    return n


def _frame(cur) -> pd.DataFrame:
    return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def read(conn, version: str, symbol: str) -> pd.DataFrame:
    """Every forecast of the version with its outcome (``target_date`` is null until scored)."""
    return _frame(conn.execute(
        "select f.*, o.target_date, o.realized_return from forecasts f left join forecast_outcomes o on o.forecast_id = f.id "
        "where f.version = %s and f.symbol = %s order by f.as_of_date, f.horizon", (version, symbol)))


def collections(conn, symbol: str) -> pd.DataFrame:
    """Collections that may have written the prices of ``symbol``: ranges, times and results."""
    return _frame(conn.execute(
        "select started_at, start_date, end_date, status from market_data_ingestion_runs "
        "where scope in ('kr_stocks', 'all') and provider = (select primary_provider from market_data_column_map "
        "where column_name = %s)", (f"kr_{symbol}_close",)))


def index_collections(conn, column: str) -> pd.DataFrame:
    """The same for one index column."""
    return _frame(conn.execute(
        "select started_at, start_date, end_date, status from market_data_ingestion_runs "
        "where scope in ('indexes', 'all') and provider = (select primary_provider from market_data_column_map "
        "where column_name = %s)", (column,)))


def add_outcomes(conn, rows: list[dict]) -> int:
    return sum(conn.execute("insert into forecast_outcomes (forecast_id, target_date, realized_return) "
                            "values (%s, %s, %s) on conflict do nothing",
                            (r["forecast_id"], r["target_date"], r["realized_return"])).rowcount for r in rows)


def log_run(conn, version, symbol, day, status, reason, scored, summary) -> None:
    conn.execute("insert into forecast_runs (version, symbol, as_of_date, status, reason, scored, summary) "
                 "values (%s, %s, %s, %s, %s, %s, %s)",
                 (version, symbol, day, status, reason, scored, None if summary is None else json.dumps(summary)))
