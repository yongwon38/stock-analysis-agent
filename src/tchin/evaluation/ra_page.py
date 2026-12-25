"""Copy a saved RA-TCHIN result into the prediction format of the performance page. Nothing is fitted.

    python -m src.tchin.evaluation.ra_page <result folder> --out experiments/<run_id>

# REQ: SPEC-§8.1-04 (no day of P), SPEC-§9-06 (source and hashes in the manifest)
RA-TCHIN forecasts a mean only, so scale and df stay empty: no range, no variance-based weight.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = {"R1-sparse": "ra_tchin_sparse"}


def convert(p: pd.DataFrame, p_start: str) -> pd.DataFrame:
    p = p[p["model_id"].isin(NAMES)]
    if p.empty or (p["target_end"] >= pd.Timestamp(p_start)).any():
        raise ValueError("no RA-TCHIN rows, or a target day in the locked period P")
    if p.duplicated(["model_id", "horizon", "origin"]).any() or p["mu_calibrated"].isna().any():
        raise ValueError("duplicate or empty forecasts")
    return pd.DataFrame({"model": p["model_id"].map(NAMES), "horizon": p["horizon"].astype("int64"),
                         "fold": p["fold_id"].astype("int64"), "date": p["origin"], "y": p["y_true"],
                         "loc": p["mu_calibrated"], "scale": np.nan, "df": np.nan}).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    src = json.loads((a.source / "manifest.json").read_text(encoding="utf-8"))
    out = convert(pd.read_parquet(a.source / "predictions.parquet"), src["p_start"])
    a.out.mkdir(parents=True, exist_ok=False)
    out.to_parquet(a.out / "predictions.parquet", index=False)

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    man = {"run_id": a.out.name, "snapshot_version": src["snapshot"]["version"],
           "snapshot_sha256": src["snapshot"]["sha256"], "p_start": src["p_start"],
           "models": sorted(out["model"].unique()), "seed": src["seed"],
           "note": "format conversion of a saved development result; loc = mu_calibrated, no scale was estimated",
           "source": {"folder": a.source.as_posix(), "performed_by": src.get("performed_by"),
                      "written_at": src["written_at"], "config_hash": src["config_hash"],
                      "code_sha256": src["code_sha256"],
                      "predictions_sha256": sha(a.source / "predictions.parquet"),
                      "manifest_sha256": sha(a.source / "manifest.json")},
           "predictions_sha256": sha(a.out / "predictions.parquet")}
    (a.out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                                         newline="\n")
    print(out.groupby(["model", "horizon"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
