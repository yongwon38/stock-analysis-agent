"""Daily forecast after the market data batch: check the data, forecast, save, score earlier forecasts.

    python -m pipelines.run_daily_forecast --dry-run     # prints, writes nothing
    python -m pipelines.run_daily_forecast --init-db     # creates the four forecast tables and registers the model

A refused day stays empty: past forecasts are never filled in later.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from src.tchin.data.source import read_wide_table
from src.tchin.serving import predict, r0, registry, store


CONFIGS = (registry.CONFIG, Path("configs/serving_r0.yaml"))  # each model runs on its own; the first is the one shown


def run(url: str, dry_run: bool = False, now: datetime | None = None, config: Path = registry.CONFIG) -> str:
    import psycopg

    cfg = registry.load_config(config)
    model, symbol, linear = registry.load(cfg["version"]), cfg["symbol"], "inputs_from" in cfg
    now = now or datetime.now(predict.KST)
    day, status, reason, rows = None, "saved", None, []
    days, move = predict.sessions(), cfg["max_daily_move"]
    with psycopg.connect(url, prepare_threshold=None, connect_timeout=30) as conn:
        runs = store.collections(conn, symbol)
        index_runs = store.index_collections(conn, r0.KOSPI) if linear else None
    raw = read_wide_table(url, r0.columns(symbol) if linear else predict.columns(symbol))
    d = predict.settled(predict.prices(raw, symbol), now, days, runs)
    try:
        day = predict.as_of_day(now, days)
        predict.check(d, day, days, model["fitted_until"], move)
        if linear:
            r0.check(raw, day, days, index_runs)
        rows = predict.forecast(registry.load(model["spread_from"]) if linear else model, d, day, cfg)
        if linear:
            rows = r0.forecast(model, raw, day, cfg, rows)
    except predict.Refused as e:
        status, reason = "refused", str(e)
    if dry_run:
        print(json.dumps({"version": cfg["version"], "as_of": str(day), "status": status, "reason": reason,
                          "last_confirmed": str(d.index[-1].date()) if len(d) else None, "rows": rows},
                         ensure_ascii=False, indent=1, default=str))
        return status
    with psycopg.connect(url, prepare_threshold=None, connect_timeout=30) as conn:
        store.register(conn, model)
        if rows and store.save(conn, model["version"], symbol, day.date(), rows) == 0:
            status = "exists"
        saved = store.read(conn, model["version"], symbol)
        outcomes, problems = predict.score(saved[saved["target_date"].isna()], d, days, move)
        n = store.add_outcomes(conn, outcomes)
        saved = store.read(conn, model["version"], symbol)
        summary = predict.summarize(saved[saved["target_date"].notna()], model, d, saved[saved["horizon"] == 1], cfg)
        reason = " ".join([*([reason] if reason else []), *dict.fromkeys(problems)]) or None
        store.log_run(conn, model["version"], symbol, day.date() if day is not None else None, status, reason, n, summary)
    print(f"{cfg['version']} {status}: as of {day.date() if day is not None else '-'}, {len(rows)} horizons, {n} scored. {reason or ''}")
    return status


def run_all(url: str, dry_run: bool = False) -> int:
    """Every model whose saving is on (a dry run prints all). One failure never stops the others."""
    import psycopg

    failed = 0
    for config in CONFIGS:
        cfg = registry.load_config(config)
        if not (dry_run or cfg.get("save", True)):
            print(f"{cfg['version']}: saving is off")
            continue
        try:
            run(url, dry_run, config=config)
        except Exception as e:  # the reason is stored without connection details
            failed = 1
            print(f"{cfg['version']} failed: {type(e).__name__}")
            if not dry_run:
                try:
                    with psycopg.connect(url, prepare_threshold=None, connect_timeout=30) as conn:
                        store.log_run(conn, cfg["version"], cfg["symbol"], None, "failed", "예측을 만드는 중 오류가 났어요.", 0, None)
                except Exception as again:
                    print(f"the failure was not recorded: {type(again).__name__}")
    return failed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--init-db", action="store_true")
    a = ap.parse_args(argv)
    load_dotenv(override=False)
    url = os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL")
    if not url:
        print("SUPABASE_DB_URL is not set.")
        return 2
    import psycopg

    if a.init_db:
        with psycopg.connect(url, prepare_threshold=None, connect_timeout=30) as conn:
            store.init(conn)
            store.verify_locked(conn)
            store.register(conn, registry.load(registry.load_config()["version"]))
        print("forecast tables are ready and append-only")
        return 0
    return run_all(url, a.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
