"""Atomic local dataset snapshot with manifest.

# REQ: SPEC-§1.2-01, SPEC-§1.2-04, SPEC-§1.2-06, SPEC-§1-04, SPEC-§8.1-04
A snapshot (``<out_dir>/<version>/``) holds
  dataset.parquet       KRX-day rows: features, masks, ages and targets (``y_h*``). Unscaled: no fitting here.
  observations.parquet  per-observation records (event_time, available_at, source_id, vintage, asset,
                        column, value) built from the FULL raw extract.
and ``<manifest_dir>/<version>.json`` records hashes and contents. Both parquet files are written into a
temporary directory and renamed into place; on any failure nothing is left behind. An existing version is
never overwritten.

The snapshot covers ALL dates, including the confirmation period P (``p_start`` in configs/splits.yaml).
P is locked by the split/evaluation code, not by dropping rows here.

CLI: ``python -m src.tchin.data.dataset --build`` reads ``SUPABASE_DB_URL`` from the environment.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import sys
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from services.data_gateway.market_data_lake.market_data_catalog import market_data_columns
from src.tchin.config import load_splits
from src.tchin.data.features import (
    DEFAULT_FEATURES_PATH,
    FeaturesConfig,
    load_features_config,
    make_features,
    make_targets,
    traded_rows,
    select_feature_columns,
)
from src.tchin.data.point_in_time import (
    DEFAULT_CONTRACT_PATH,
    align_point_in_time,
    load_contract,
    load_max_ages,
    observation_records,
)
from src.tchin.data.source import SourceUnavailable, read_wide_table

TARGET_CLOSE = "kr_005930_close"
VINTAGE_NOTE = (
    "vintage is snapshot-level (the UTC extract timestamp); the wide table has no per-cell write "
    "timestamps, so every observation carries the same vintage."
)
P_NOTE = (
    "The snapshot contains all dates including the confirmation period P (p_start onward). P is locked by "
    "the split and evaluation code (enforced there), not by dropping rows here."
)


@dataclass
class SnapshotManifest:
    version: str
    created_at: str
    vintage: str
    sha256: str
    observations_sha256: str
    rows: int
    observation_rows: int
    date_min: str
    date_max: str
    feature_columns: list[str]
    target_columns: list[str]
    contract_sha256: str
    features_cfg_sha256: str
    max_age_default: int
    p_start: str
    p_note: str
    vintage_note: str
    source_columns_nonnull: dict[str, int]
    labels_masked_no_trade: dict[str, int]
    source_columns_nonnull_before_p: dict[str, int]
    dropped_empty_columns: list[str]
    dropped_sparse_columns: list[str]
    min_source_observations: int
    build_notes: dict[str, str]
    absent_from_source_columns: list[str]
    target_nonnull: dict[str, int]
    # REQ: SPEC-§1.1-05, PAPER-§2.1-10 (DEVIATIONS.md 2026-12-23): inputs removed by an approved deviation
    deviation_excluded_columns: list[str] = field(default_factory=list)
    # REQ: SPEC-§1.1-06, PAPER-§2.1-11: returns set to NaN by the futures roll rule, per column (whole snapshot)
    roll_masked_returns: dict[str, int] = field(default_factory=dict)
    price_note: str = ("kr_005930_close is split-adjusted (yfinance auto_adjust=False), not dividend-adjusted "
                       "(design §8.5).")
    extra: dict = field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    frame.to_parquet(path, engine="pyarrow", index=False)


def _catalog_maps(columns: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    by_name = {c.column_name: c for c in market_data_columns()}
    source_ids, assets = {}, {}
    for col in columns:
        meta = by_name[col]
        symbol = meta.provider_symbol or meta.ticker or meta.column_name
        source_ids[col] = f"{meta.primary_provider}:{symbol}"
        assets[col] = meta.asset_id or meta.column_name
    return source_ids, assets


def _frames(
    raw: pd.DataFrame,
    cfg: FeaturesConfig,
    *,
    vintage: str,
    horizons: tuple[int, ...],
    contract_path: str,
    p_start: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], list[str], dict[str, int], dict[str, int],
           dict[str, int], dict[str, int]]:
    contract = load_contract(contract_path)
    for name, (asset, market) in cfg.excess_return_features.items():
        # REQ: SPEC-§1.1-04, SPEC-§1.2-03 — same-day difference only for two KR_SAME_DAY series
        rules = {contract.get(asset), contract.get(market)}
        if rules != {"KR_SAME_DAY"}:
            raise ValueError(f"{name}: {asset} and {market} must both be KR_SAME_DAY (got {sorted(map(str, rules))})")
    present = [c for c in cfg.columns if c in raw.columns]
    absent = [c for c in cfg.columns if c not in raw.columns]
    # Never silently drop a column that has data: only columns with zero non-null values are dropped.
    # Selection counts use rows before p_start only, so the confirmation period P never decides column choice.
    dev = raw.loc[raw.index < pd.Timestamp(p_start)]
    dropped_empty = [c for c in present if not dev[c].notna().any()]
    # Sparse rule: fewer than min_source_observations non-null source values -> dropped and recorded.
    dropped_sparse = [c for c in present if c not in dropped_empty
                      and int(dev[c].notna().sum()) < cfg.min_source_observations]
    usable = [c for c in present if c not in dropped_empty and c not in dropped_sparse]
    if TARGET_CLOSE not in usable:
        raise ValueError(f"{TARGET_CLOSE} is required but absent or empty in the extract")
    pit = align_point_in_time(
        raw, contract, max_age=cfg.max_age_default, max_ages=load_max_ages(contract_path), columns=usable
    )
    report: dict = {}
    features = make_features(pit, cfg, report=report)
    if pit[TARGET_CLOSE].isna().any():
        raise ValueError("target close has gaps on KRX trading days")
    traded_or_none = traded_rows(pit, TARGET_CLOSE)
    traded = traded_or_none if traded_or_none is not None else pd.Series(True, index=pit.index)
    targets = make_targets(pit[TARGET_CLOSE], horizons, traded=traded)
    unmasked = make_targets(pit[TARGET_CLOSE], horizons)
    masked_counts = {c: int((unmasked[c].notna() & targets[c].isna()).sum()) for c in targets.columns}
    # origin_traded: False on no-trade rows (volume 0/NaN); rows are kept, later tasks decide on origins.
    data = pd.concat([features, pd.Series(traded.to_numpy(), index=pit.index, name="origin_traded"), targets],
                     axis=1)
    data.index.name = "trade_date"
    source_ids, assets = _catalog_maps(usable)
    obs = observation_records(raw[usable], contract, source_ids=source_ids, assets=assets, vintage=vintage)
    nonnull = {c: int(raw[c].notna().sum()) for c in present}
    nonnull_dev = {c: int(dev[c].notna().sum()) for c in present}
    return (data.reset_index(), obs, dropped_empty, dropped_sparse, absent, nonnull, masked_counts, nonnull_dev,
            report["roll_masked_returns"])


def build_snapshot(
    out_dir: Path,
    *,
    database_url: str,
    version: str,
    manifest_dir: Path | None = None,
    features_path: str = DEFAULT_FEATURES_PATH,
    contract_path: str = DEFAULT_CONTRACT_PATH,
    min_observations: int | None = None,
) -> SnapshotManifest:
    out_dir = Path(out_dir)
    manifest_dir = Path(manifest_dir) if manifest_dir is not None else Path("data/manifests")
    final_dir = out_dir / version
    final_manifest = manifest_dir / f"{version}.json"
    if final_dir.exists() or final_manifest.exists():
        raise FileExistsError(f"snapshot {version} already exists; snapshots are immutable")

    cfg = load_features_config(features_path)
    if min_observations is not None:  # test hook; the real build uses configs/features.yaml
        cfg = dataclasses.replace(cfg, min_source_observations=min_observations)
    splits = load_splits()
    raw = read_wide_table(database_url, list(cfg.columns))  # raises SourceUnavailable; nothing written yet
    vintage = datetime.now(timezone.utc).isoformat(timespec="seconds")
    data, obs, dropped_empty, dropped_sparse, absent, nonnull, masked, nonnull_dev, roll_masked = _frames(
        raw, cfg, vintage=vintage, horizons=splits.horizons, contract_path=contract_path,
        p_start=pd.Timestamp(splits.p_start),
    )

    token = uuid.uuid4().hex[:8]
    tmp_dir = out_dir / f".tmp-{version}-{token}"
    tmp_manifest = manifest_dir / f".tmp-{version}-{token}.json"
    promoted = False
    try:
        tmp_dir.mkdir(parents=True)
        manifest_dir.mkdir(parents=True, exist_ok=True)
        _write_parquet(data, tmp_dir / "dataset.parquet")
        _write_parquet(obs, tmp_dir / "observations.parquet")
        target_cols = [c for c in data.columns if c.startswith("y_h")]
        manifest = SnapshotManifest(
            version=version,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            vintage=vintage,
            sha256=_sha256_file(tmp_dir / "dataset.parquet"),
            observations_sha256=_sha256_file(tmp_dir / "observations.parquet"),
            rows=int(len(data)),
            observation_rows=int(len(obs)),
            date_min=str(data["trade_date"].min().date()),
            date_max=str(data["trade_date"].max().date()),
            feature_columns=select_feature_columns(data.drop(columns=["trade_date"])),
            target_columns=target_cols,
            contract_sha256=_sha256_file(Path(contract_path)),
            features_cfg_sha256=_sha256_file(Path(features_path)),
            max_age_default=cfg.max_age_default,
            p_start=splits.p_start.isoformat(),
            p_note=P_NOTE,
            vintage_note=VINTAGE_NOTE,
            source_columns_nonnull=nonnull,
            labels_masked_no_trade=masked,
            source_columns_nonnull_before_p=nonnull_dev,
            dropped_empty_columns=dropped_empty,
            dropped_sparse_columns=dropped_sparse,
            min_source_observations=cfg.min_source_observations,
            build_notes={
                "max_age_default": f"{cfg.max_age_default} KRX trading days (configs/features.yaml); values older than this are masked, never forward-filled.",
                "database_url": "read from SUPABASE_DB_URL, falling back to DATABASE_URL (same as the pipelines); read-only SELECTs.",
                "no_trade_rows": "KR stock rows with volume 0/NaN: price/volume change features NaN+mask; origin_traded=False; rows kept.",
                "deviation_excluded_columns": "removed from the inputs by approved DEVIATIONS.md rows (SPEC-§1.1-05 / PAPER-§2.1-10, 2026-12-23); not read from the DB.",
                "roll_masked_returns": "continuous-futures returns of the roll-day observation and the first observation after an estimated roll date (XNYS sessions, configs/features.yaml futures_roll) set to NaN with mask 1; counted over the whole snapshot including P.",
            },
            absent_from_source_columns=absent,
            target_nonnull={c: int(data[c].notna().sum()) for c in target_cols},
            deviation_excluded_columns=list(cfg.deviation_excluded_columns),
            roll_masked_returns=roll_masked,
        )
        tmp_manifest.write_text(
            json.dumps(asdict(manifest), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(tmp_dir, final_dir)
        promoted = True
        os.replace(tmp_manifest, final_manifest)
    except BaseException:
        if promoted:
            shutil.rmtree(final_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_manifest.unlink(missing_ok=True)
    if dropped_empty or dropped_sparse or absent:
        print(f"[snapshot {version}] dropped empty: {dropped_empty}; sparse: {dropped_sparse}; absent from source: {absent}")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the local S0 dataset snapshot (read-only DB access).")
    parser.add_argument("--build", action="store_true", required=True)
    parser.add_argument("--version", required=True, help="new snapshot version, e.g. s0_v3 (immutable)")
    parser.add_argument("--out-dir", default="data/clean")
    parser.add_argument("--manifest-dir", default="data/manifests")
    args = parser.parse_args(argv)
    load_dotenv(override=False)
    url = os.environ.get("SUPABASE_DB_URL") or os.environ.get("DATABASE_URL")  # same fallback as the pipelines
    if not url:
        print("SUPABASE_DB_URL (or DATABASE_URL) is not set; cannot build the snapshot.", file=sys.stderr)
        return 2
    try:
        m = build_snapshot(Path(args.out_dir), database_url=url, version=args.version,
                           manifest_dir=Path(args.manifest_dir))
    except SourceUnavailable as exc:
        print(f"source unavailable: {exc}", file=sys.stderr)
        return 3
    print(f"built {m.version}: rows={m.rows} {m.date_min}..{m.date_max} features={len(m.feature_columns)} "
          f"sha256={m.sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
