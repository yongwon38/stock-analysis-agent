"""D0: the development snapshot with Samsung and SK hynix prices from one source.

    python -m src.tchin.stdf.snapshot

``s0_v4`` mixes a price feed that misses 32 opens and one trading day (2007-03-02), and has wrong volumes in early 2023.
The new snapshot takes OHLCV of both stocks from Naver and leaves every other column as collected. Rows from the locked
period on are not copied, so the file cannot leak them. ``s0_v4`` is not changed.
"""
# REQ: STDF-SPEC-§3 (Stage 0: corrected snapshot), SPEC-§8.1-04
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from src.tchin.config import load_splits
from src.tchin.data.dataset import _frames, _sha256_file, _write_parquet
from src.tchin.data.features import (
    DEFAULT_FEATURES_PATH,
    load_features_config,
    select_feature_columns,
)
from src.tchin.data.point_in_time import DEFAULT_CONTRACT_PATH
from src.tchin.ra import run as rr

CONFIG = Path("configs/stdf_net.yaml")
NAVER = Path("data/raw/panel_v1_naver")
SOURCES = {"kr_005930": "005930", "kr_000660": "000660"}


def corrected(raw: pd.DataFrame, naver: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """Every column of the listed stocks replaced by the other source; its days are added, none is dropped."""
    out, log = raw.copy(), {}
    for prefix, q in naver.items():
        cols = [c for c in raw.columns if c.startswith(prefix)]
        out = out.reindex(out.index.union(q.index))
        old = raw[cols].reindex(out.index)
        for c in cols:
            out[c] = q[c.rsplit("_", 1)[1]].reindex(out.index).astype(float)
        close = f"{prefix}_close"
        both = old[close].notna() & out[close].notna()
        gap = (out[close] / old[close] - 1).abs()[both]
        log[prefix] = {"days_added": [str(d.date()) for d in out.index[out[close].notna() & old[close].isna()]],
                       "days_without_new_price": int((out[close].isna() & old[close].notna()).sum()),
                       "closes_changed_over_5bp": int((gap > 5e-4).sum())}
    return out, log


def main() -> int:
    cfg, splits = rr.load_config(CONFIG), load_splits()
    name, p_start = cfg["snapshot"], pd.Timestamp(splits.p_start)
    final, manifest = Path("data/clean") / name, Path("data/manifests") / f"{name}.json"
    if final.exists() or manifest.exists():
        raise SystemExit(f"{name} exists; snapshots are immutable")
    obs = pd.read_parquet(Path("data/clean") / cfg["before_snapshot"] / "observations.parquet")
    vintage = str(obs["vintage"].iloc[0])
    raw = obs[obs["event_time"] < p_start].pivot(index="event_time", columns="column", values="value")
    naver = {}
    for prefix, s in SOURCES.items():
        q = pd.read_parquet(NAVER / f"{s}.parquet").set_index("trade_date")
        q.index = pd.DatetimeIndex(q.index).astype("datetime64[ns]")
        naver[prefix] = q[q.index < p_start]
    new, log = corrected(raw, naver)
    data, records, *_ = _frames(new, load_features_config(DEFAULT_FEATURES_PATH), vintage=vintage, horizons=splits.horizons,
                                contract_path=DEFAULT_CONTRACT_PATH, p_start=p_start)
    final.mkdir(parents=True)
    _write_parquet(data, final / "dataset.parquet")
    _write_parquet(records, final / "observations.parquet")
    manifest.write_text(json.dumps({
        "version": name, "from": cfg["before_snapshot"], "vintage": vintage, "p_start": splits.p_start.isoformat(),
        "sha256": _sha256_file(final / "dataset.parquet"), "observations_sha256": _sha256_file(final / "observations.parquet"),
        "naver_sha256": {s: _sha256_file(NAVER / f"{s}.parquet") for s in SOURCES.values()},
        "rows": len(data), "date_min": str(data["trade_date"].min().date()), "date_max": str(data["trade_date"].max().date()),
        "feature_columns": select_feature_columns(data.drop(columns=["trade_date"])), "changes": log,
        "price_note": "split-adjusted price returns without dividends, the definition of s0_v4",
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(log, indent=1), len(data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
