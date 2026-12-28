"""Panel training table: the asset's own features and labels for many KOSPI stocks on the common KRX calendar.

Market and macro inputs are the same for every stock on a day, so they stay in the s0 snapshot and are joined by
date. The stock's own inputs take the place of the Samsung group: same columns, same definitions, same code.

Universe: at the first trading day of each year, stocks are ranked by mean traded value over the previous 250 KRX
days; the top N are members for that year (delisted names included until their last trade). Nothing after the
ranking day is used, so a stock is never in the panel because it later survived or grew.

A stock counts only from its KOSPI listing date: names that moved over from KOSDAQ later are not members before the
move, because today's KOSPI list would otherwise bring in stocks for having grown.

The sources restate old prices for a later capital reduction, but Naver does not restate the volumes, so price x
volume before the reduction is inflated many times by an event that had not happened yet. Such a reduction leaves a
long trading halt after which the volume level falls by the same multiple; ``restated_factor`` finds it and the
traded value before it is divided by that multiple. The stock is corrected, not dropped: dropping it would remove
names because they later got into trouble. The factor is used for the ranking only, never as a feature. A few names
with several reductions stay ranked too high. Yahoo restates volumes too (checked on 465 recorded splits and
reductions: the volume level does not move with the ratio), so its stocks are never corrected; a volume fall there is
real, mostly a holding company after a spin-off.

Two source errors: Naver cuts restated prices at 1,000,000 KRW (those days count as days without a price), and Yahoo
has impossible volumes for two stocks before 2004/2008 (a stock whose past-year value is over 5 times Samsung's is
not ranked that year).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.data.features import (
    TARGET_CLOSE,
    TARGET_PREFIX,
    load_features_config,
    make_features,
    make_targets,
    traded_rows,
)
from src.tchin.data.panel_clean import classify_moves
from src.tchin.data.point_in_time import align_point_in_time, load_contract

TARGET_SYMBOL = "005930"
FIELDS = ("open", "high", "low", "close", "volume")
RANK_DAYS, MIN_TRADED, MAX_RANK = 250, 200, 100
HALT_DAYS, RESTATED_MIN = 8, 3.0
NAVER_PRICE_CAP, MAX_VS_TARGET = 1_000_000, 5.0
HOLDOUT_MOD = 5


def is_holdout(symbol: str) -> bool:
    # SK Hynix is an input of every stock (the hynix group), so it can never be an unseen stock.
    return symbol not in (TARGET_SYMBOL, "000660") and int(hashlib.sha256(symbol.encode()).hexdigest(), 16) % HOLDOUT_MOD == 0


def own_features(prices: pd.DataFrame, days: pd.DatetimeIndex, kospi_ret: pd.Series, error_days: pd.DatetimeIndex,
                 horizons) -> pd.DataFrame:
    """The Samsung-group columns and the labels, computed for one stock (``prices`` indexed by trade date)."""
    cfg = load_features_config()
    cols = tuple(f"{TARGET_PREFIX}_{f}" for f in FIELDS)
    excess = [k for k, (asset, _) in cfg.excess_return_features.items() if asset == TARGET_CLOSE]
    cfg = dataclasses.replace(cfg, columns=cols, level_columns=frozenset(), futures_roll={}, excess_return_features={})
    raw = prices[list(FIELDS)].set_axis(list(cols), axis=1)
    pit = align_point_in_time(raw, load_contract(), max_age=cfg.max_age_default, days=days)
    error = pd.Series(days.isin(error_days), index=days)
    out = make_features(pit, cfg, target_error_rows=error)
    for name in excess:  # REQ: SPEC-§1.1-04
        out[name] = out[f"{TARGET_CLOSE}__ret"] - kospi_ret
        out[f"{name}__mask"] = out[name].isna().astype("int8")
    close = pit[TARGET_CLOSE]
    traded = traded_rows(pit, TARGET_CLOSE)
    y = make_targets(close, horizons, traded=traded)
    n_err = error.astype(int).cumsum()
    for h in horizons:  # a label that spans an erroneous price move is unobserved
        y[f"y_h{h}"] = y[f"y_h{h}"].where(n_err.shift(-h) == n_err)
    return pd.concat([out, y, traded.rename("origin_traded")], axis=1)


def restated_factor(volume: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """Per day: product of the later volume-level falls of at least RESTATED_MIN times across a halt of HALT_DAYS+."""
    v = volume.reindex(days[(days >= volume.index[0]) & (days <= volume.index[-1])]).fillna(0).to_numpy(float)
    out, traded = np.ones(len(v)), np.flatnonzero(v > 0)
    for j in np.flatnonzero(np.diff(traded) >= HALT_DAYS):
        a, b = traded[j], traded[j + 1]
        before, after = v[max(0, a - 120):a + 1], v[b + 5:b + 125]
        before, after = before[before > 0], after[after > 0]
        if min(len(before), len(after)) >= 20 and np.median(before) / np.median(after) >= RESTATED_MIN:
            out[:b] *= np.median(before) / np.median(after)
    idx = days[(days >= volume.index[0]) & (days <= volume.index[-1])]
    return pd.Series(out, index=idx).reindex(volume.index).ffill().bfill()


def ranking_value(f: pd.DataFrame, days: pd.DatetimeIndex, listing_date: str | None) -> pd.Series:
    """Traded value per KRX day for the yearly ranking; NaN without a trade and before the KOSPI listing."""
    # REQ: SPEC-§1.2-07
    idx = pd.DatetimeIndex(f["trade_date"])
    v = pd.Series((f["close"] * f["volume"]).where(f["volume"] > 0).to_numpy(float), index=idx)
    if f["source"].iloc[0] == "naver":
        v = v / restated_factor(pd.Series(f["volume"].to_numpy(float), index=idx), days)
    if listing_date:
        v = v.where(idx >= pd.Timestamp(listing_date))
    return v.reindex(days)


def yearly_ranks(value: pd.DataFrame, holdout: pd.Series) -> pd.DataFrame:
    """[year, symbol, rank, rank_train] from traded value [day x symbol] (NaN = no trade), past days only.

    ``rank`` counts every stock; ``rank_train`` only the stocks that may be trained on. The target asset is always
    a member (rank_train 0).
    """
    out = []
    years = value.index.year
    for year in sorted(set(years))[1:]:
        first = int(np.argmax(years == year))
        past = value.iloc[max(0, first - RANK_DAYS):first]
        # Alive now: traded within the last 5 days. Enough history: MIN_TRADED traded days in the window.
        ok = (past.notna().sum() >= MIN_TRADED) & past.iloc[-5:].notna().any()
        if TARGET_SYMBOL in past:
            ok &= ~(past.mean() > MAX_VS_TARGET * past[TARGET_SYMBOL].mean())
        v = past.loc[:, ok].mean().sort_values(ascending=False, kind="mergesort")
        r = pd.DataFrame({"year": year, "symbol": v.index, "rank": np.arange(1, len(v) + 1)})
        pool = r["symbol"].ne(TARGET_SYMBOL) & ~r["symbol"].map(holdout).astype(bool)
        r["rank_train"] = np.where(r["symbol"].eq(TARGET_SYMBOL), 0, np.where(pool, pool.cumsum() + 1, np.nan))
        out.append(r)
    return pd.concat(out, ignore_index=True)


def build(panel: str, snapshot: str, horizons=(1, 5, 20, 60, 120), max_rank: int = MAX_RANK, holdout=is_holdout) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """``holdout`` symbol -> bool: stocks that may never be trained on."""
    raw = Path("data/raw") / panel
    man = json.loads(Path(f"data/manifests/{panel}.json").read_text("utf-8"))
    snap = pd.read_parquet(f"data/clean/{snapshot}/dataset.parquet")
    snap = snap[snap["trade_date"] < man["locked_from"]].set_index("trade_date")  # REQ: SPEC-§8.1-04
    days = pd.DatetimeIndex(snap.index)
    decision = pd.read_parquet(f"data/clean/{panel}/stocks.parquet").set_index("symbol")
    info = {s["symbol"]: s for s in man["symbols"]}
    use = [s for s, r in decision.iterrows() if r["decision"] != "excluded" and r["operating_company"]]
    prices, value = {}, {}
    for s in use:
        f = pd.read_parquet(raw / "prices" / f"{s}.parquet")
        if f["source"].iloc[0] == "naver":
            f = f[f["close"] != NAVER_PRICE_CAP].reset_index(drop=True)
        if f.empty:
            continue
        prices[s] = f
        value[s] = ranking_value(f, days, info[s]["listing_date"])
    ranks = yearly_ranks(pd.DataFrame(value), pd.Series({s: holdout(s) for s in prices}))
    ranks = ranks[(ranks["rank"] <= max_rank) | (ranks["rank_train"] <= max_rank)].reset_index(drop=True)
    sectors = sorted({info[s]["industry"] or "" for s in use})
    frames = []
    for s in sorted(ranks["symbol"].unique()):
        f = prices[s]
        gone = info[s]["delisting_date"]
        kind = classify_moves(f, bool(gone) and gone[:10] < man["locked_from"])
        f = f.set_index(pd.DatetimeIndex(f["trade_date"]))
        o = own_features(f, days, snap["index_kospi_close__ret"], f.index[(kind == "error").to_numpy()], horizons)
        if s == TARGET_SYMBOL:  # the target's rows are the snapshot's own (it also holds 4 halted days as rows)
            o = snap[o.columns].copy()
            for h in horizons:  # REQ: SPEC-§8.1-04 — labels that end inside P
                o.iloc[-h:, o.columns.get_loc(f"y_h{h}")] = np.nan
        else:
            o = o.loc[f.index.min(): f.index.max()]
        o = o.astype("float32")
        o.insert(0, "symbol", s)
        frames.append(o.rename_axis("trade_date").reset_index())
    table = pd.concat(frames, ignore_index=True)
    meta = {s: {"sector": sectors.index(info[s]["industry"] or ""), "holdout": holdout(s), "name": info[s]["name"],
                "status": info[s]["status"]} for s in ranks["symbol"].unique()}
    return table, ranks, {"assets": meta, "n_sectors": len(sectors), "raw_sha256": man["sha256"],
                          "snapshot": snapshot, "p_start": man["locked_from"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="panel_v1")
    ap.add_argument("--snapshot", default="s0_v4")
    a = ap.parse_args()
    table, ranks, meta = build(a.panel, a.snapshot)
    out = Path("data/clean") / a.panel
    table.to_parquet(out / "own.parquet", index=False)
    ranks.to_parquet(out / "ranks.parquet", index=False)
    meta["own_sha256"] = hashlib.sha256((out / "own.parquet").read_bytes()).hexdigest()
    meta["ranks_sha256"] = hashlib.sha256((out / "ranks.parquet").read_bytes()).hexdigest()
    Path(f"data/manifests/{a.panel}_train.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    t = ranks[ranks["rank_train"] <= MAX_RANK]
    print("rows", len(table), "stocks", table["symbol"].nunique(), "ever trained", t["symbol"].nunique(),
          "holdout", ranks[ranks["rank_train"].isna()]["symbol"].nunique())
    st = {s: m["status"] for s, m in meta["assets"].items()}
    print("delisted members per year", t[t["symbol"].map(st) == "delisted"].groupby("year").size().to_dict())
    print("members per year", t.groupby("year").size().to_dict())


if __name__ == "__main__":
    main()
