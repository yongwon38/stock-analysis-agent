"""Read-only before/after checks for the S0 backfill (SELECT only, never prints the URL).

  python scripts/s0_backfill_check.py before  # stats + 200-cell presample
  python scripts/s0_backfill_check.py after   # stats + exact comparison of the presample
"""
import json
import os
import random
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

TABLE = "market_data_daily_wide"
OUT = Path(".superpowers/sdd/2026-12-19-s0-data-and-p0-baselines")
PRESAMPLE = OUT / "backfill_presample.json"

KR2 = ["kr_005930", "kr_000660"]
TARGETS = (
    [f"kr_005930_{f}" for f in ("open", "high", "low", "close", "volume")]
    + ["kr_000660_close", "kr_000660_volume"]
    + [f"us_{t}_{f}" for t in ("nvda", "tsm", "asml", "aapl", "mu", "googl", "meta", "amzn", "tm", "tsla", "gm", "vz", "t") for f in ("close", "volume")]
    + [f"index_{i}_close" for i in ("kospi", "kosdaq", "kospi200", "sp500", "nasdaq100", "dow", "sox", "vix")]
    + [f"fx_{i}_close" for i in ("usd_krw", "dxy", "jpy_krw", "usd_jpy", "eur_usd", "cny_krw")]
    + [f"commodity_{i}_close" for i in ("wti", "brent", "gold", "copper", "natural_gas")]
    + ["rate_us_10y", "rate_us_30y"]
    + [f"{k}_{f}_net_buy" for k in KR2 for f in ("foreign", "institution", "pension")]
    + ["rate_us_2y_ust", "rate_us_10y_ust", "rate_us_2y_10y_spread_ust"]
)


def connect():
    load_dotenv(override=False)
    url = os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL")
    if not url:
        sys.exit("NO_DB_URL")
    return psycopg.connect(url, prepare_threshold=None)


def all_columns(cur):
    cur.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name=%s "
        "AND data_type='double precision' ORDER BY ordinal_position",
        (TABLE,),
    )
    return [r[0] for r in cur.fetchall()]


def stats(cur, cols):
    out = {}
    for c in cols:
        cur.execute(f'SELECT count("{c}"), min(trade_date) FILTER (WHERE "{c}" IS NOT NULL), '
                    f'max(trade_date) FILTER (WHERE "{c}" IS NOT NULL) FROM {TABLE}')
        n, lo, hi = cur.fetchone()
        out[c] = {"non_null": n, "first": str(lo) if lo else None, "last": str(hi) if hi else None}
    return out


def main():
    mode = sys.argv[1]
    with connect() as conn, conn.cursor() as cur:
        cols = all_columns(cur)
        st = stats(cur, cols)
        cur.execute(f"SELECT count(*), min(trade_date), max(trade_date) FROM {TABLE}")
        n, lo, hi = cur.fetchone()
        result = {"rows": n, "first": str(lo), "last": str(hi), "columns": st}
        if mode == "before":
            present = [c for c in TARGETS if c in cols and st[c]["non_null"] > 0]
            rng = random.Random(20261219)
            cells = []
            seen = set()
            while len(cells) < 200:
                c = rng.choice(present)
                cur.execute(f'SELECT trade_date, "{c}" FROM {TABLE} WHERE "{c}" IS NOT NULL '
                            f"ORDER BY md5(trade_date::text || %s) LIMIT 1 OFFSET %s",
                            (str(rng.random()), rng.randrange(st[c]["non_null"])))
                row = cur.fetchone()
                if row and (c, str(row[0])) not in seen:
                    seen.add((c, str(row[0])))
                    cells.append({"column": c, "date": str(row[0]), "value": row[1]})
            PRESAMPLE.write_text(json.dumps({"cells": cells, "stats": result}), encoding="utf-8")
            result["sampled"] = len(cells)
        else:
            pre = json.loads(PRESAMPLE.read_text(encoding="utf-8"))
            changed = []
            for cell in pre["cells"]:
                cur.execute(f'SELECT "{cell["column"]}" FROM {TABLE} WHERE trade_date=%s', (cell["date"],))
                row = cur.fetchone()
                now = row[0] if row else None
                if now != cell["value"]:
                    changed.append({**cell, "now": now})
            result["compared"] = len(pre["cells"])
            result["changed"] = len(changed)
            result["changed_cells"] = changed
        print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
