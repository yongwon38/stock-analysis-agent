"""panel_v2 plus the prices of 2024-12-19 to 2026-12-18, as panel_v3, for the look at 2025-2026 (configs/p_view.yaml).

    python -m src.tchin.data.panel_extend --download     Naver prices from 2024-06 of every stock still listed then
    python -m src.tchin.data.panel_extend                snapshot copy, raw panel_v3 and its manifest

Old rows are copied unchanged. The new rows of a stock are put on the scale of its old rows with the price and volume
ratios of their last common days, because Naver restates a later split over its whole history. A stock listed after
panel_v2 was made is added with all its Naver rows. panel_v2 and s0_v4 are never changed.

# REQ: SPEC-§1.2-01, SPEC-§1.2-05, SPEC-§1.2-07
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

from src.tchin.data import panel_collect as pc
from src.tchin.data.panel_fill import PRICES, URL

OLD, NEW = Path("data/raw/panel_v2"), Path("data/raw/panel_v3")
LATER = Path("data/raw/panel_v3_naver")
FROM, LIMIT = "2024-06-01", "2026-12-19"  # first day asked for, first day not used
SNAPSHOT, COPY = "s0_v4", "s0_v4_view"
NEAR, TOLERANCE = 10, 0.005


def fetch(symbol: str) -> pd.DataFrame:
    import requests

    last = (pd.Timestamp(LIMIT) - pd.Timedelta(days=1)).strftime("%Y%m%d")
    r = requests.get(URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"}, params={
        "symbol": symbol, "requestType": 1, "startTime": FROM.replace("-", ""), "endTime": last, "timeframe": "day"})
    r.raise_for_status()
    f = pd.DataFrame([x[:6] for x in ast.literal_eval(r.text.strip())[1:]], columns=["trade_date", *PRICES, "volume"])
    f["trade_date"] = pd.to_datetime(f["trade_date"])
    return f[f["trade_date"] < LIMIT].astype(dict.fromkeys([*PRICES, "volume"], "float64"))


def rows(symbol: str, n: pd.DataFrame, source: str, like: pd.DataFrame) -> pd.DataFrame:
    """Naver rows in the panel's schema. A halted day (Naver: open, high and low 0) keeps the close as its prices."""
    f = n.copy()
    for c in ("open", "high", "low"):
        f[c] = f[c].where(f[c] > 0, f["close"])
    f = f.assign(symbol=symbol, adj_close=np.nan, dividend=0.0, split=0.0, source=source,
                 available_at=f["trade_date"].dt.tz_localize("Asia/Seoul") + pd.Timedelta(hours=18))
    return f[like.columns.tolist()].astype(like.dtypes.to_dict())


def extend(old: pd.DataFrame, n: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """(old rows, then the later rows of ``n`` on their scale; what happened)."""
    last = old["trade_date"].max()
    a, b = old.set_index("trade_date"), n.set_index("trade_date")
    new = n[n["trade_date"] > last]
    if new.empty:
        return old, "no_later_rows"
    good = a.index[(a["volume"] > 0) & (a["close"] > 0)].intersection(b.index[(b["volume"] > 0) & (b["close"] > 0)])[-NEAR:]
    if len(good):
        price, volume = a["close"][good] / b["close"][good], a["volume"][good] / b["volume"][good]
        what = "scaled" if (price / price.median() - 1).abs().max() <= TOLERANCE else "ratio_differs"
        price, volume = price.median(), volume.median()
    else:  # halted during all common days: the standing close gives the price ratio, and with it the volume ratio
        both = a.index[a["close"] > 0].intersection(b.index[b["close"] > 0])
        if not len(both):
            return old, "no_common_day"
        price = a["close"][both[-1]] / b["close"][both[-1]]
        volume, what = 1 / price, "scaled_on_halted_days"
    new = new.assign(volume=new["volume"] * volume, **{c: new[c] * price for c in PRICES})
    return pd.concat([old, rows(old["symbol"].iloc[0], new, old["source"].iloc[0], old)], ignore_index=True), what


def candidates() -> pd.DataFrame:
    """The list of panel_v2 as it is, plus the stocks listed since."""
    import FinanceDataReader as fdr

    path = LATER / "candidates.parquet"
    if path.exists():
        return pd.read_parquet(path)
    old = pd.read_parquet(OLD / "candidates.parquet")
    now = pc.build_candidates(fdr.StockListing("KRX"), fdr.StockListing("KRX-DELISTING"), fdr.StockListing("KRX-DESC"), LIMIT)
    out = pd.concat([old, now[~now["symbol"].isin(old["symbol"])]], ignore_index=True)
    LATER.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    cands = candidates()
    alive = cands[~(cands["delisting_date"] < pc.P_START)]["symbol"]
    if a.download:
        for i, s in enumerate(alive, 1):
            path = LATER / f"{s}.parquet"
            if not path.exists():
                fetch(s).to_parquet(path, index=False)
                time.sleep(0.2)
            if i % 100 == 0:
                print(i, "/", len(alive), flush=True)
        return

    man = json.loads(Path(f"data/manifests/{SNAPSHOT}.json").read_text("utf-8"))
    to = Path("data/clean") / COPY
    to.mkdir(parents=True, exist_ok=True)
    for name in ("dataset.parquet", "observations.parquet"):
        shutil.copy2(Path("data/clean") / SNAPSHOT / name, to / name)
    man |= {"version": COPY, "p_start": LIMIT, "copy_of": SNAPSHOT, "opened_by": "user decision 2026-12-28, configs/p_view.yaml"}
    Path(f"data/manifests/{COPY}.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), "utf-8")

    if NEW.exists():
        shutil.rmtree(NEW)
    (NEW / "prices").mkdir(parents=True)
    cands.to_parquet(NEW / "candidates.parquet", index=False)
    log, seen = json.loads((OLD / "coverage.json").read_text("utf-8")), {}
    like = pd.read_parquet(OLD / "prices" / "000660.parquet").iloc[:0]
    for s in cands["symbol"]:
        old, late = OLD / "prices" / f"{s}.parquet", LATER / f"{s}.parquet"
        n = pd.read_parquet(late) if late.exists() else None
        if old.exists():
            f = pd.read_parquet(old)
            if n is not None and len(n):
                f, seen[s] = extend(f, n)
        elif s not in log and n is not None and len(n):
            f, seen[s] = rows(s, n, "naver", like), "new_stock"
        else:
            log.setdefault(s, {"source": "naver", "result": "no_data"})
            continue
        f.to_parquet(NEW / "prices" / f"{s}.parquet", index=False)
        log[s] = {**log.get(s, {"source": "naver", "truncated": False}), "result": "ok", **pc.quality(f)}
    (NEW / "coverage.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), "utf-8")
    cov = pd.DataFrame.from_dict(log, orient="index").rename_axis("symbol").reset_index()
    path = Path("data/manifests/panel_v3.json")
    m = pc.write_manifest(cands, cov, NEW, path)
    what = pd.Series(seen)
    m |= {"end": str((pd.Timestamp(LIMIT) - pd.Timedelta(days=1)).date()), "locked_from": LIMIT, "extends": "panel_v2",
          "opened_by": "user decision 2026-12-28, configs/p_view.yaml", "later_rows": {k: int(v) for k, v in what.value_counts().items()},
          "not_plain": {k: sorted(what.index[what == k]) for k in what.unique() if k not in ("scaled", "new_stock")}}
    path.write_text(json.dumps(m, ensure_ascii=False, indent=1), "utf-8")
    print(m["later_rows"], m["not_plain"], m["rows"])


if __name__ == "__main__":
    main()
