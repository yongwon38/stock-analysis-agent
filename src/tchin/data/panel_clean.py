"""Find impossible daily price moves in the raw panel and decide what may be used for training.

User-approved rule (2026-12-23): a stock with repeated errors is left out; a stock with one or two keeps its
data, but every return that spans such a day is blank; raw prices are never changed.

A move above 31% (the daily limit is 15%, 30% from 2015-06-15) is an error unless it is explained by
- a halt: no trading on the previous row, or more than 10 calendar days since it (kept, reported);
- the first five rows after listing, or the final trading before a delisting, which has no price limit (kept:
  blanking it would hide the losses of failed companies).

# REQ: SPEC-§1.2-07, PAPER-§2.2-05
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

LIMIT = 0.31
MAX_ERRORS = 2       # "one or two"; more = repeated
HALT_GAP_DAYS = 10
FIRST_ROWS = 5
FINAL_ROWS = 10      # the final trading lasts 7 trading days


def classify_moves(f: pd.DataFrame, delisted_before_end: bool) -> pd.Series:
    """'' or one of 'halt', 'first_days', 'final_trading', 'error' for every row (dates ascending)."""
    move = (f["close"] / f["close"].shift(1) - 1).abs() > LIMIT
    n = np.arange(len(f))
    halt = (f["volume"].shift(1) == 0) | (f["volume"] == 0) | (f["trade_date"].diff().dt.days > HALT_GAP_DAYS)
    kind = np.select([n < FIRST_ROWS, delisted_before_end & (n >= len(f) - FINAL_ROWS), halt],
                     ["first_days", "final_trading", "halt"], "error")
    return pd.Series(np.where(move, kind, ""), index=f.index)


def forward_log_return(close: pd.Series, error: pd.Series, h: int) -> pd.Series:
    """log(close[t+h] / close[t]), blank when any day in (t, t+h] is an error."""
    r = np.log(close.shift(-h) / close)
    bad = error.astype(int).cumsum()
    return r.where(bad.shift(-h) == bad)


def past_log_return(close: pd.Series, error: pd.Series, h: int) -> pd.Series:
    """log(close[t] / close[t-h]) under the same rule."""
    return forward_log_return(close, error, h).shift(h)


def build(raw: Path, manifest: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per stock with its decision, one row per move above the limit)."""
    stocks, moves = [], []
    for s in manifest["symbols"]:
        if s["result"] != "ok":
            continue
        f = pd.read_parquet(raw / "prices" / f"{s['symbol']}.parquet")
        gone = bool(s["delisting_date"]) and s["delisting_date"][:10] < manifest["locked_from"]
        kind = classify_moves(f, gone)
        n = int((kind == "error").sum())
        stocks.append({"symbol": s["symbol"], "name": s["name"], "status": s["status"], "rows": len(f), "errors": n,
                       "operating_company": s["operating_company"],
                       "decision": "excluded" if n > MAX_ERRORS else "blank_days" if n else "clean"})
        hit = kind[kind != ""]
        moves.append(pd.DataFrame({"symbol": s["symbol"], "trade_date": f["trade_date"][hit.index], "kind": hit,
                                   "move": (f["close"] / f["close"].shift(1) - 1)[hit.index]}))
    return pd.DataFrame(stocks), pd.concat(moves, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="panel_v1")
    name = ap.parse_args().name
    manifest = json.loads(Path(f"data/manifests/{name}.json").read_text("utf-8"))
    stocks, moves = build(Path("data/raw") / name, manifest)
    out = Path("data/clean") / name
    out.mkdir(parents=True, exist_ok=True)
    stocks.to_parquet(out / "stocks.parquet", index=False)
    moves.to_parquet(out / "moves.parquet", index=False)
    summary = {
        "rule": {"limit": LIMIT, "max_errors": MAX_ERRORS, "halt_gap_days": HALT_GAP_DAYS,
                 "first_rows": FIRST_ROWS, "final_rows": FINAL_ROWS, "approved": "2026-12-23"},
        "raw_sha256": manifest["sha256"],
        "moves": {k: int(v) for k, v in moves["kind"].value_counts().items()},
        "decision": {k: int(v) for k, v in stocks["decision"].value_counts().items()},
        "excluded": stocks[stocks["decision"] == "excluded"][["symbol", "name", "status", "errors"]].to_dict("records"),
        "blank_days": [{"symbol": r.symbol, "date": str(r.trade_date.date()), "move": round(float(r.move), 4)}
                       for r in moves[moves["kind"] == "error"].merge(
                           stocks[stocks["decision"] == "blank_days"][["symbol"]], on="symbol").itertuples()],
    }
    Path(f"data/manifests/{name}_clean.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), "utf-8")
    print(summary["moves"], summary["decision"], stocks.groupby(["status", "decision"]).size().to_dict())
    print(pd.DataFrame(summary["excluded"]).sort_values("errors", ascending=False).to_string())


if __name__ == "__main__":
    main()
