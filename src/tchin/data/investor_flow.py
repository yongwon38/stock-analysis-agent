"""s0_v4 + Samsung investor-flow features -> snapshot s0_v4_flow.

    python -m src.tchin.data.investor_flow

- net amount / total traded amount of foreign, institution and pension investors over 1, 5 and 20 days
- lagged one KRX day: publication before the 18:00 cutoff is not confirmed, so day t uses flows up to day t-1
- before 2005-10-26 the source holds zeros that mean "missing" -> NaN with mask 1; nothing is filled
Later corrections of past flows by the source cannot be seen in one download.
"""
# REQ: SPEC-§1.1-01, PAPER-§2.1-08, SPEC-§1.2-01, SPEC-§1.2-02, SPEC-§1.2-05, SPEC-§9-06
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from src.tchin.train.manifest import sha256_file, utc_now

RAW = Path("data/raw/kis_investor/005930.parquet")
FIRST, LAG = "2005-10-26", 1
WINDOWS = (1, 5, 20)
INVESTORS = {"foreign": "frgn", "inst": "orgn", "pension": "fund"}


def load_raw(path: Path = RAW) -> pd.DataFrame:
    raw = pd.read_parquet(path)
    raw = raw.set_index(pd.to_datetime(raw["stck_bsop_date"])).sort_index().drop(columns="stck_bsop_date")
    raw = raw.apply(pd.to_numeric, errors="coerce")
    return raw[raw.index >= FIRST]


def flow_features(raw: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Rows follow ``dates``. Net amounts are in million KRW; the total is brought to the same unit."""
    unit = 1e6 if (raw["acml_tr_pbmn"] / (raw["stck_clpr"] * raw["acml_vol"])).median() > 0.5 else 1.0
    total, out = (raw["acml_tr_pbmn"] / unit).reindex(dates), {}
    for name, col in INVESTORS.items():
        net = raw[f"{col}_ntby_tr_pbmn"].reindex(dates)
        for w in WINDOWS:
            den = total.rolling(w, min_periods=w).sum()
            r = (net.rolling(w, min_periods=w).sum() / den.where(den > 0)).shift(LAG)
            key = f"kr_005930_flow_{name}__{w}d"
            out[key], out[key + "__mask"] = r.to_numpy(), r.isna().astype(int).to_numpy()
    return pd.DataFrame(out)


def main() -> int:
    base = pd.read_parquet("data/clean/s0_v4/dataset.parquet")
    man = json.loads(Path("data/manifests/s0_v4.json").read_text(encoding="utf-8"))
    add = flow_features(load_raw(), pd.DatetimeIndex(base["trade_date"])).set_index(base.index)
    path = Path("data/clean/s0_v4_flow/dataset.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([base, add], axis=1).to_parquet(path)
    man |= {"version": "s0_v4_flow", "feature_columns": [*man["feature_columns"], *add.columns],
            "sha256": sha256_file(path), "created_at": utc_now(),
            "extra": {"base": "s0_v4", "base_created_at": man["created_at"], "flow": __doc__,
                      "flow_available_at": f"18:00 KST of the KRX day {LAG} day after the trade date",
                      "flow_raw_sha256": sha256_file(RAW)}}
    Path("data/manifests/s0_v4_flow.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(len(man["feature_columns"]), "features", man["sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
