"""Fill the trading days on which Yahoo lacks most Korean prices, from Naver, into a new raw panel.

    python -m src.tchin.data.panel_fill --download     Naver history of every Yahoo stock (about 10 minutes)
    python -m src.tchin.data.panel_fill                data/raw/panel_v1 -> data/raw/panel_v2

On those days Yahoo gives no row, or a row that repeats the last close with volume 0. The source panel is never
changed. A day is filled only when the stock really traded on it (Naver volume > 0), and only when both sources differ
by one constant price ratio in the days before and after it, because they may restate a split differently.

# REQ: SPEC-§1.2-01, SPEC-§1.2-05, SPEC-§8.1-04
"""
from __future__ import annotations

import argparse
import ast
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.data.panel_collect import P_START, START, write_manifest

SOURCE, FILLED = "panel_v1", "panel_v2"
NAVER = Path("data/raw/panel_v1_naver")
URL = "https://api.finance.naver.com/siseJson.naver"
MIN_SHARE = 0.9     # a day on which fewer of the listed Yahoo stocks traded is a hole of the source
NEAR = 10           # traded days on each side that give the ratio
TOLERANCE = 0.005   # largest difference of the ratio between the two sides
PRICES = ["open", "high", "low", "close"]


def fetch(symbol: str) -> pd.DataFrame:
    import requests
    last = (pd.Timestamp(P_START) - pd.Timedelta(days=1)).strftime("%Y%m%d")
    r = requests.get(URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"}, params={
        "symbol": symbol, "requestType": 1, "startTime": START.replace("-", ""), "endTime": last, "timeframe": "day"})
    r.raise_for_status()
    rows = ast.literal_eval(r.text.strip())[1:]
    f = pd.DataFrame([x[:6] for x in rows], columns=["trade_date", *PRICES, "volume"])
    f["trade_date"] = pd.to_datetime(f["trade_date"])
    f = f[f["trade_date"] < P_START]  # REQ: SPEC-§8.1-04
    return f.astype(dict.fromkeys([*PRICES, "volume"], "float64"))


def download(symbols: list[str], out: Path = NAVER, pause: float = 0.2) -> None:
    out.mkdir(parents=True, exist_ok=True)
    streak = 0
    for i, s in enumerate(symbols, 1):
        path = out / f"{s}.parquet"
        if path.exists():
            continue
        try:
            fetch(s).to_parquet(path, index=False)
            streak = 0
        except Exception as exc:  # retried on the next run; a broken source stops the run
            streak += 1
            print(s, type(exc).__name__, flush=True)
            if streak >= 10:
                raise
        if i % 100 == 0:
            print(i, "/", len(symbols), flush=True)
        time.sleep(pause)


def hole_days(traded: pd.DataFrame) -> pd.DatetimeIndex:
    """Days on which under MIN_SHARE of the stocks between their first and last trade traded (day x stock booleans)."""
    alive = traded.cummax() & traded[::-1].cummax()[::-1]
    return traded.index[traded.sum(axis=1) < MIN_SHARE * alive.sum(axis=1)]


def fill_stock(f: pd.DataFrame, n: pd.DataFrame, holes: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    """(rows of ``f`` with the holes filled from ``n``, what happened to each hole)."""
    f = f.copy()
    f["trade_date"] = pd.to_datetime(f["trade_date"])
    a, b = f.set_index("trade_date"), n.set_index("trade_date")
    good = a.index[(a["volume"] > 0) & (a["close"] > 0)]
    b = b[(b["volume"] > 0) & (b[PRICES] > 0).all(axis=1)]
    both = good.intersection(b.index).difference(holes)
    price, volume = a["close"].reindex(both) / b["close"].reindex(both), a["volume"].reindex(both) / b["volume"].reindex(both)
    new, seen = [], {"filled": 0, "not_traded": 0, "ratio_differs": 0, "already_there": 0}
    for d in holes:
        if d in good:
            seen["already_there"] += 1
            continue
        if d not in b.index or not len(good) or not good[0] < d < good[-1]:
            seen["not_traded"] += 1
            continue
        k = both.searchsorted(d)
        before, after = price.iloc[max(0, k - NEAR):k], price.iloc[k:k + NEAR]
        if len(before) < 3 or len(after) < 3 or abs(before.median() / after.median() - 1) > TOLERANCE:
            seen["ratio_differs"] += 1
            continue
        near = slice(max(0, k - NEAR), k + NEAR)
        row = {"symbol": f["symbol"].iloc[0], "trade_date": d, **(b.loc[d, PRICES] * price.iloc[near].median()).to_dict(),
               "volume": b.loc[d, "volume"] * volume.iloc[near].median(), "adj_close": np.nan, "dividend": 0.0, "split": 0.0,
               "available_at": d.tz_localize("Asia/Seoul") + pd.Timedelta(hours=18), "source": f["source"].iloc[0]}
        if d in a.index:  # a dividend or split written on the placeholder row stays
            row |= {c: a.loc[d, c] for c in ("dividend", "split")}
        new.append(row)
        seen["filled"] += 1
    if new:
        add = pd.DataFrame(new)[f.columns.tolist()]
        add["available_at"] = add["available_at"].astype(f["available_at"].dtype)
        add["trade_date"] = add["trade_date"].astype(f["trade_date"].dtype)
        f = pd.concat([f[~f["trade_date"].isin(add["trade_date"])], add]).sort_values("trade_date").reset_index(drop=True)
    return f, seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    raw, out = Path("data/raw") / SOURCE, Path("data/raw") / FILLED
    log = json.loads((raw / "coverage.json").read_text("utf-8"))
    yahoo = sorted(s for s, e in log.items() if e["result"] == "ok" and e["source"] == "yahoo")
    if a.download:
        download(yahoo)
        return
    days = pd.DatetimeIndex(pd.read_parquet("data/clean/s0_v4/dataset.parquet", columns=["trade_date"])["trade_date"])
    days = days[days < P_START]
    prices = {s: pd.read_parquet(raw / "prices" / f"{s}.parquet") for s in yahoo}
    traded = pd.DataFrame({s: pd.Series(True, index=pd.DatetimeIndex(f["trade_date"][f["volume"] > 0])).reindex(days, fill_value=False)
                           for s, f in prices.items()})
    holes = hole_days(traded)
    if out.exists():
        shutil.rmtree(out)
    (out / "prices").mkdir(parents=True)
    for p in raw.glob("prices/*.parquet"):
        if p.stem not in prices:
            shutil.copy2(p, out / "prices" / p.name)
    shutil.copy2(raw / "candidates.parquet", out / "candidates.parquet")
    seen = {}
    for s, f in prices.items():
        path = NAVER / f"{s}.parquet"
        g, seen[s] = fill_stock(f, pd.read_parquet(path), holes) if path.exists() else (f, {"no_naver_file": 1})
        g.to_parquet(out / "prices" / f"{s}.parquet", index=False)
        log[s] |= {"rows": len(g), "zero_volume_days": int((g["volume"] == 0).sum())}
    (out / "coverage.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), "utf-8")
    cov = pd.DataFrame.from_dict(log, orient="index").rename_axis("symbol").reset_index()
    path = Path(f"data/manifests/{FILLED}.json")
    m = write_manifest(pd.read_parquet(out / "candidates.parquet"), cov, out, path)
    total = pd.DataFrame(seen).T.sum().astype(int).to_dict()
    m |= {"filled_from": {"source": SOURCE, "by": "naver", "days": [str(d.date()) for d in holes], "stock_days": total,
                          "ratio_differs": {s: v["ratio_differs"] for s, v in seen.items() if v.get("ratio_differs")}},
          "missing": f"{SOURCE} with the listed days filled; everything else as delivered"}
    path.write_text(json.dumps(m, ensure_ascii=False, indent=1), "utf-8")
    print(len(holes), "days", total)
    print([str(d.date()) for d in holes])


if __name__ == "__main__":
    main()
