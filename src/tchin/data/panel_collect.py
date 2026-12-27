"""Collect daily prices of KOSPI common stocks, delisted names included, for panel training.

The candidate list is every KOSPI common stock listed today plus every one delisted since 2000, so no
stock is chosen for having survived or grown. The panel members are picked later, per fold, from data
available at that fold. Files go to ``data/raw/<name>/`` (git-ignored) and nothing is written to the DB.
Collection stops before the locked period P.

# REQ: SPEC-§1.2-01, SPEC-§1.2-07, PAPER-§2.2-05, SPEC-§7-04, SPEC-§8.1-04
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Callable

import pandas as pd

START = "2000-01-04"
P_START = "2024-12-19"  # first locked day; never collected here
FIELDS = ["open", "high", "low", "close", "adj_close", "volume", "dividend", "split"]
NAVER_ROW_CAP = 3000
_NOT_OPERATING = r"리츠|스팩|기업인수목적|인프라투융자|맥쿼리인프라|선박투자|부동산투자"


class RateLimited(RuntimeError):
    """The source refused the request for its rate; the name must be retried, not recorded as empty."""


def build_candidates(live: pd.DataFrame, delisted: pd.DataFrame, desc: pd.DataFrame, before: str = P_START) -> pd.DataFrame:
    """One row per KOSPI common stock that was listed at any time from START to the day before ``before``."""
    a = live[live["Market"] == "KOSPI"].rename(columns={"Code": "symbol", "Name": "name"})[["symbol", "name"]]
    d = desc.rename(columns={"Code": "symbol"})
    a = a.merge(d[["symbol", "ListingDate", "Industry"]].drop_duplicates("symbol"), on="symbol", how="left")
    a["delisting_date"], a["reason"], a["to_symbol"], a["status"] = pd.NaT, None, None, "live"
    b = delisted[(delisted["Market"] == "KOSPI") & (delisted["SecuGroup"] == "주권")
                 & (delisted["Kind"] == "보통주")]
    b = b.rename(columns={"Symbol": "symbol", "Name": "name", "DelistingDate": "delisting_date",
                          "Reason": "reason", "ToSymbol": "to_symbol"})
    b = b[["symbol", "name", "ListingDate", "Industry", "delisting_date", "reason", "to_symbol"]].copy()
    b["status"] = "delisted"
    out = pd.concat([a, b], ignore_index=True).rename(
        columns={"ListingDate": "listing_date", "Industry": "industry"})
    out["symbol"] = out["symbol"].astype(str)
    for c in ("listing_date", "delisting_date"):
        out[c] = pd.to_datetime(out[c])
    # Korean common shares have a code ending in 0; preferred shares do not.
    out = out[out["symbol"].str.endswith("0")]
    out = out[~(out["delisting_date"] < START) & ~(out["listing_date"] >= before)]
    out["operating_company"] = ~out["name"].str.contains(_NOT_OPERATING, na=False)
    return out.sort_values(["symbol", "status"]).drop_duplicates("symbol").reset_index(drop=True)


def normalize(raw: pd.DataFrame, symbol: str, source: str) -> pd.DataFrame:
    """Common schema, dates before P only, with the time each row became available."""
    names = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adj_close",
             "Volume": "volume", "Dividends": "dividend", "Stock Splits": "split"}
    f = raw.rename(columns=names).reindex(columns=FIELDS).astype("float64")
    idx = pd.DatetimeIndex(raw.index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Seoul").tz_localize(None)
    f.index = idx.normalize().astype("datetime64[ns]")
    f = f[(f.index >= START) & (f.index < P_START)].sort_index()
    f = f.rename_axis("trade_date").reset_index()
    # Same rule as the other Korean prices (KR_SAME_DAY): usable from 18:00 KST of the trade date.
    f["available_at"] = f["trade_date"].dt.tz_localize("Asia/Seoul") + pd.Timedelta(hours=18)
    f.insert(0, "symbol", symbol)
    f["source"] = source
    return f


def quality(f: pd.DataFrame) -> dict:
    """Counts only; suspicious values are reported, never altered."""
    c = f["close"]
    r = (c / c.shift(1) - 1).abs()
    return {"rows": len(f), "first": str(f["trade_date"].min().date()), "last": str(f["trade_date"].max().date()),
            "duplicate_dates": int(f["trade_date"].duplicated().sum()),
            "missing_close": int(c.isna().sum()), "nonpositive_close": int((c <= 0).sum()),
            "zero_volume_days": int((f["volume"] == 0).sum()),
            # The daily limit is 15% until 2015-06-14 and 30% after, so larger moves need a look.
            "moves_over_31pct": int((r > 0.31).sum())}


def fetch_yahoo(symbol: str) -> pd.DataFrame:
    import yfinance as yf
    from yfinance.exceptions import YFRateLimitError
    try:
        return yf.Ticker(f"{symbol}.KS").history(start=START, end=P_START, auto_adjust=False, actions=True)
    except YFRateLimitError as exc:
        raise RateLimited(symbol) from exc


def fetch_naver(symbol: str) -> pd.DataFrame:
    import FinanceDataReader as fdr
    return fdr.DataReader(symbol, START, "2024-12-18")


def collect(cands: pd.DataFrame, out: Path, fetchers: dict[str, Callable[[str], pd.DataFrame]],
            pause: float = 0.2, max_failures: int = 15, sleep: Callable[[float], None] = time.sleep) -> pd.DataFrame:
    """Fetch each candidate once; finished names are skipped, so an interrupted run can be restarted.

    A name whose source answered with no rows is recorded as ``no_data``. An error is recorded as
    ``error`` and retried on the next run; ``max_failures`` errors in a row stop the run.
    """
    (out / "prices").mkdir(parents=True, exist_ok=True)
    log_path = out / "coverage.json"
    log = json.loads(log_path.read_text("utf-8")) if log_path.exists() else {}
    streak, begin = 0, time.perf_counter()
    for i, row in enumerate(cands.itertuples(), 1):
        if log.get(row.symbol, {}).get("result") in ("ok", "no_data"):
            continue
        source = "yahoo" if row.status == "live" else "naver"
        entry: dict = {"source": source}
        for wait in (0, 30, 120):
            sleep(wait)
            try:
                raw = fetchers[source](row.symbol)
                f = normalize(raw, row.symbol, source) if raw is not None and len(raw) else None
                if f is None or f.empty:
                    entry["result"] = "no_data"
                else:
                    f.to_parquet(out / "prices" / f"{row.symbol}.parquet", index=False)
                    entry.update(result="ok", truncated=source == "naver" and len(raw) >= NAVER_ROW_CAP, **quality(f))
                entry.pop("error", None)
                break
            except RateLimited:
                entry.update(result="error", error="RateLimited")
            except Exception as exc:  # recorded per name; the streak limit stops a broken source
                entry.update(result="error", error=type(exc).__name__)
                break
        streak = streak + 1 if entry["result"] == "error" else 0
        log[row.symbol] = entry
        if i % 25 == 0 or streak >= max_failures:
            log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1), "utf-8")
            print(f"{i}/{len(cands)} {time.perf_counter() - begin:.0f}s", flush=True)
        if streak >= max_failures:
            raise RuntimeError(f"{streak} errors in a row; stopped at {row.symbol}")
        sleep(pause)
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1), "utf-8")
    return pd.DataFrame.from_dict(log, orient="index").rename_axis("symbol").reset_index()


def write_manifest(cands: pd.DataFrame, cov: pd.DataFrame, out: Path, path: Path) -> dict:
    files = sorted((out / "prices").glob("*.parquet"))
    digest = hashlib.sha256()
    for p in files:
        digest.update(p.name.encode())
        digest.update(hashlib.sha256(p.read_bytes()).digest())
    m = cands.merge(cov, on="symbol", how="left")
    # The Naver source serves only the latest 3000 days, so a long history can miss its beginning.
    expected = m["listing_date"].clip(lower=pd.Timestamp(START)).fillna(pd.Timestamp(START))
    m["history_starts_late"] = (pd.to_datetime(m["first"]) - expected).dt.days > 60
    manifest = {
        "name": out.name, "start": START, "end": "2024-12-18", "locked_from": P_START,
        "collected_on": str(pd.Timestamp.now(tz="Asia/Seoul").date()),
        "available_at": "trade date 18:00 Asia/Seoul (KR_SAME_DAY)",
        "price": "close is split-adjusted, not dividend-adjusted; adj_close, dividend and split only from yahoo",
        "missing": "kept as delivered: no fill, no row added or removed",
        "candidates": {k: int(v) for k, v in m["status"].value_counts().items()},
        "result": {f"{s}/{r}": int(n) for (s, r), n in m.groupby(["status", "result"]).size().items()},
        "history_starts_late": {k: int(v) for k, v in m[m["history_starts_late"]]["status"].value_counts().items()},
        "rows": int(m["rows"].sum()), "files": len(files), "sha256": digest.hexdigest(),
        "symbols": json.loads(m.to_json(orient="records", date_format="iso", force_ascii=False)),
    }
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), "utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="panel_v1")
    ap.add_argument("--limit", type=int, help="random sample size, for timing")
    args = ap.parse_args()
    import FinanceDataReader as fdr
    out = Path("data/raw") / args.name
    out.mkdir(parents=True, exist_ok=True)
    listing = out / "candidates.parquet"
    if listing.exists():
        cands = pd.read_parquet(listing)
    else:
        cands = build_candidates(fdr.StockListing("KRX"), fdr.StockListing("KRX-DELISTING"),
                                 fdr.StockListing("KRX-DESC"))
        cands.to_parquet(listing, index=False)
    print(cands["status"].value_counts().to_dict(), "operating", int(cands["operating_company"].sum()), flush=True)
    run = cands.sample(args.limit, random_state=0) if args.limit else cands
    cov = collect(run, out, {"yahoo": fetch_yahoo, "naver": fetch_naver})
    if args.limit:
        print(cov.to_string())
        return
    m = write_manifest(cands, cov, out, Path("data/manifests") / f"{args.name}.json")
    print({k: m[k] for k in ("candidates", "result", "rows", "files")})


if __name__ == "__main__":
    main()
