"""Korean ETFs as further panel targets (HR-SPEC §7, §7.2; HR-PAPER §6).

    python -m src.tchin.hr.etf

Same source, cleaning rule, features and labels as the stocks of panel_v1; prices from Yahoo, no key, no day of P.
The list holds funds that still exist today, so closed funds are missing; results with ETFs are a robustness check.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from src.tchin.data import panel_collect as pc
from src.tchin.data.panel_clean import classify_moves
from src.tchin.data.panel_dataset import own_features
from src.tchin.hr.panel import CONFIG, ETF
from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf

HORIZONS = (1, 5, 20, 60, 120)
MAX_HOLE_DAYS = 60  # after a longer hole only the later part is used: the move over the hole is no daily return


def main() -> int:
    cfg = rr.load_config(CONFIG)
    snap = pd.read_parquet("data/clean/s0_v4/dataset.parquet")
    snap = snap[snap["trade_date"] < pc.P_START].set_index("trade_date")  # REQ: SPEC-§8.1-04
    days, raw = pd.DatetimeIndex(snap.index), Path("data/raw/etf_v1")
    raw.mkdir(parents=True, exist_ok=True)
    ETF.parent.mkdir(parents=True, exist_ok=True)
    frames, seen = [], {}
    for s in cfg["panel"]["etfs"]:
        f = raw / f"{s}.parquet"
        if not f.exists():
            pc.normalize(pc.fetch_yahoo(s), s, "yahoo").to_parquet(f, index=False)
        p = pd.read_parquet(f).dropna(subset=["close"])
        hole = p["trade_date"].diff().dt.days > MAX_HOLE_DAYS  # the source has none of 2007-02 .. 2009-04
        p = p[hole.cumsum() == hole.sum()].reset_index(drop=True)
        kind = classify_moves(p, False)
        p = p.set_index(pd.DatetimeIndex(p["trade_date"]))
        bad = p.index[(kind == "error").to_numpy()]
        o = own_features(p, days, snap["index_kospi_close__ret"], bad, HORIZONS).loc[p.index.min(): p.index.max()].astype("float32")
        o.insert(0, "symbol", s)
        frames.append(o.rename_axis("trade_date").reset_index())
        seen[s] = {**pc.quality(p.reset_index(drop=True)), "error_moves": len(bad), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    t = pd.concat(frames, ignore_index=True)
    t.to_parquet(ETF, index=False)
    Path("data/manifests/etf_v1.json").write_text(json.dumps({
        "source": "yahoo finance (daily OHLCV)", "available_at": "18:00 KST of the trade date", "locked_from": str(pc.P_START),
        "limits": "funds that exist today only; prices before a hole of more than 60 days are dropped", "collected_at": mf.utc_now(), "funds": seen,
        "own_sha256": hashlib.sha256(ETF.read_bytes()).hexdigest()}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(pd.DataFrame(seen).T.drop(columns="sha256").to_string())
    print(t.groupby("symbol")["kr_005930_close__ret"].describe().round(4).to_string(), t["trade_date"].max())
    return 0


if __name__ == "__main__":
    sys.exit(main())
