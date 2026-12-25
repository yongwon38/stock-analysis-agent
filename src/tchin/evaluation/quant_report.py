"""Evaluate saved runs under the fixed rules of design §8.9 and write the performance page's data file.

    python -m src.tchin.evaluation.quant_report --single experiments/<run> ... --panel experiments/<run> ...
        --out-dir experiments/<name>

# REQ: SPEC-§8.1-04, SPEC-§8.1-05, SPEC-§8.1-11, SPEC-§8.1-12, SPEC-§7-05, PAPER-§7.2-05~08
Every figure on the page comes from this file; the page only formats.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.tchin.evaluation import forecast as fc
from src.tchin.evaluation import portfolio as pf
from src.tchin.evaluation.backtest import load_prices

DEFAULT_OUT = Path("app/performance/performance.json")
TARGET = "005930"
MIN_YEAR_SHARE = 0.9
KEEP = ("final_krw", "total_return", "cagr", "vol", "sharpe", "max_drawdown", "calmar", "beta", "alpha", "alpha_t",
        "luck_adjusted", "verdict", "exposure", "turnover_per_year")


@dataclass
class Strategy:
    model: str
    horizon: int
    rule: str
    target: np.ndarray    # [T, S] weights by signal day on the market's dates
    signal_days: np.ndarray  # [T] bool


def clean(v):
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(v) else float(f"{v:.5g}")
    return v.item() if isinstance(v, np.generic) else v


def worst_drawdowns(equity: np.ndarray, at: np.ndarray) -> list[int]:
    """Deepest daily drawdown (per mille) since the previous plotted day, so a sparse chart hides no loss."""
    e = np.asarray(equity, float)
    dd = e / np.maximum(np.maximum.accumulate(e), 1.0) - 1
    return [round(float(dd[(at[i - 1] + 1 if i else 0):k + 1].min()) * 1000) for i, k in enumerate(at)]


def evaluate(m: pf.Market, strategies: list[Strategy], benchmark: dict[int, np.ndarray], a: int, b: int,
             year: bool, reference: pd.Series | None = None) -> dict:
    """One table on rows a..b-1 of the market; every strategy starts with the same money on the first day."""
    w = m.window(a, b)
    sims, rows, bench_rows, curves, bench_eq = {}, [], [], {}, {}
    for h, target in benchmark.items():
        by_cost = [pf.simulate(w, target[a:b], h, c) for c in pf.COSTS]
        bench_eq[h] = [x["equity"] for x in by_cost]
        out = [pf.summarize(x, x["equity"], h) for x in by_cost]
        bench_rows.append({"horizon": h, **{k: out[0][k] for k in KEEP if k in out[0]},
                           "costs": [{k: o[k] for k in ("final_krw", "sharpe", "cagr")} for o in out]})
        curves[f"benchmark|{h}"] = by_cost[0]["equity"]
    for s in strategies:
        if year and s.signal_days[a:b].sum() < MIN_YEAR_SHARE * (b - a):
            continue
        h = s.horizon
        by_cost = [pf.simulate(w, s.target[a:b], h, c) for c in pf.COSTS]
        out = [pf.summarize(x, e, h) for x, e in zip(by_cost, bench_eq[h], strict=True)]
        rows.append({"model": s.model, "horizon": h, "rule": s.rule, **out[0],
                     "costs": [{k: o[k] for k in ("final_krw", "sharpe", "cagr", "alpha")} for o in out]})
        curves[f"{s.model}|{h}|{s.rule}"] = by_cost[0]["equity"]
    pf.add_luck_and_verdict(rows)
    if year:  # too few independent observations for a test
        for r in rows:
            r["alpha_t"], r["luck_adjusted"], r["verdict"] = None, None, None
    idx = w.dates
    if reference is not None:
        ref = reference.reindex(idx).ffill().to_numpy(float)
        curves["kospi"] = ref / ref[0]
    if year:
        at = np.unique(np.r_[np.arange(0, len(idx), 5), len(idx) - 1])
    else:
        at = np.unique(np.r_[0, pd.Series(np.arange(len(idx)), idx).groupby(idx.to_period("M")).last().to_numpy()])
    out = {"start": str(idx[0].date()), "end": str(idx[-1].date()), "n_trials": rows[0]["n_trials"] if rows else 0,
            "horizons": sorted({r["horizon"] for r in rows}),
            "rows": rows, "benchmark": [r for r in bench_rows if r["horizon"] in {x["horizon"] for x in rows}],
            "dates": [str(d.date()) for d in idx[at]],
            "curves": {k: [round(float(v) * 1000) for v in e[at]] for k, e in curves.items()},
            "drawdowns": {k: worst_drawdowns(e, at) for k, e in curves.items()}}
    if not year:  # returns of the months ending at dates[1:], per mille
        out["monthly"] = {k: [round(float(v) * 1000) for v in e[at][1:] / np.r_[1.0, e[at][1:-1]] - 1]
                          for k, e in curves.items()}
    return out


def periods(m: pf.Market, strategies: list[Strategy], benchmark: dict[int, np.ndarray],
            reference: pd.Series | None = None) -> list[dict]:
    """The whole period (first common to last common signal), then each full year, newest first."""
    first = max(int(np.flatnonzero(s.signal_days)[0]) for s in strategies)
    last = min(int(np.flatnonzero(s.signal_days)[-1]) for s in strategies)
    some_open = m.ok.any(axis=1)
    end = last + 1
    while end < len(m.dates) and not some_open[end]:
        end += 1
    if end >= len(m.dates):
        raise ValueError("no open after the last signal inside the allowed period")
    out = [{"id": "all", **evaluate(m, strategies, benchmark, first, end + 1, False, reference)}]
    years = m.dates.year.to_numpy()
    for y in range(int(years[-1]), int(years[first]), -1):
        at = np.flatnonzero((years == y) & some_open)
        a, b = int(np.flatnonzero(years == y)[0]), int(at[-1]) + 1
        out.append({"id": str(y), **evaluate(m, strategies, benchmark, a, b, True, reference)})
    return out


def _load(dirs: list[Path], name: str) -> tuple[pd.DataFrame, list[dict]]:
    mans = [json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in dirs]
    if len({(m["snapshot_sha256"], m["p_start"]) for m in mans}) != 1:
        raise ValueError("runs use different snapshots or P boundaries; they are not comparable")
    frames, seen = [], set()
    for d in dirs:
        p = pd.read_parquet(d / name)
        frames.append(p[~p["model"].isin(seen)])
        seen |= set(p["model"])
    pred = pd.concat(frames, ignore_index=True)
    pred["date"] = pd.DatetimeIndex(pred["date"])
    if (pred["date"] >= pd.Timestamp(mans[0]["p_start"])).any():
        raise ValueError("predictions reach the locked period P")  # REQ: SPEC-§8.1-04
    return pred, mans


def single_stock(pred: pd.DataFrame, px: pd.DataFrame, kospi: pd.Series) -> list[dict]:
    m = pf.make_market(px[["open"]].set_axis([TARGET], axis=1),
                       px[["close"]].where(px["open"].notna().to_numpy()[:, None]).set_axis([TARGET], axis=1))
    strategies = []
    for (name, h), g in pred.groupby(["model", "horizon"], sort=False):
        g = g.set_index("date").reindex(m.dates)
        has = g["loc"].notna().to_numpy()
        rules = [("switch", np.where(has, (g["loc"] > 0).astype(float), np.nan))]
        if g["scale"].notna().any():  # a mean-only model has no variance to weight by
            rules.append(("weight", pf.mean_variance_weight(g["loc"], g["scale"],
                                                            g["df"].fillna(np.inf).clip(upper=1e6))))
        for rule, w in rules:
            if has.sum() != np.isfinite(w).sum():
                raise ValueError(f"{name} h={h}: weight undefined for a saved forecast")
            strategies.append(Strategy(name, int(h), rule, np.asarray(w)[:, None], has))
    hold = {int(h): np.ones((len(m.dates), 1)) for h in sorted(pred["horizon"].unique())}
    out = periods(m, strategies, hold, kospi)
    for p in out:
        sub = pred if p["id"] == "all" else pred[pred["date"].dt.year == int(p["id"])]
        extra = {}
        for (name, h), g in sub.groupby(["model", "horizon"], sort=False):
            b = sub[(sub["model"] == "hist_mean") & (sub["horizon"] == h)]
            d = fc.direction_metrics(g["y"], g["loc"], int(h))
            extra[(name, h)] = {"r2_oos": fc.r2_oos(g["y"].to_numpy(), g["loc"].to_numpy(), b["loc"].to_numpy()),
                                **{k: d[k] for k in ("dir_hit_rate", "dir_always_up_rate", "dir_precision_up",
                                                     "dir_hit_rate_when_down")}}
        for r in p["rows"]:
            r.update(extra[(r["model"], r["horizon"])])
    return out


def panel_universes(pred: pd.DataFrame, raw: Path, moves: Path, dates: pd.DatetimeIndex, kospi: pd.Series) -> dict:
    """{universe: periods}: the training universe of each size, and the stocks no model was trained on."""
    symbols = sorted(pred["symbol"].unique())
    whole = pf.load_panel_market(raw, moves, symbols, dates)
    mom = pf.momentum(whole)
    pred = pred.assign(size=pred["model"].str.extract(r"_n(\d+)$")[0].astype(int))
    tables = {f"n{n}": pred[(pred["size"] == n) & (pred["group"] != "holdout")] for n in sorted(pred["size"].unique())}
    tables["holdout"] = pred[pred["group"] == "holdout"]
    out = {}
    for key, t in tables.items():
        use = sorted(t["symbol"].unique())
        cols = [whole.symbols.index(s) for s in use]
        m = pf.Market(whole.dates, use, whole.gap[:, cols], whole.day[:, cols], whole.ok[:, cols], whole.last[cols],
                      whole.close[:, cols])
        strategies, bench, signal = [], {}, {}
        for (name, h), g in t.groupby(["model", "horizon"], sort=False):
            h = int(h)
            label = name if key == "holdout" else re.sub(r"_n\d+$", "", name)
            score = g.pivot(index="date", columns="symbol", values="loc").reindex(index=m.dates, columns=use)
            days = score.notna().any(axis=1).to_numpy()
            strategies.append(Strategy(label, h, "top", pf.top_weights(score, m), days))
            y = g.pivot(index="date", columns="symbol", values="y").reindex(index=m.dates, columns=use)
            signal[(label, h)] = (score, y)
            if h not in bench:
                known = score.notna()
                bench[h] = pf.top_weights(score, m, everyone=True)
                own = g.pivot(index="date", columns="symbol", values="bench_loc").reindex(index=m.dates, columns=use)
                for other, s in (("momentum", mom[use].where(known)), ("own_mean", own)):
                    strategies.append(Strategy(other, h, "top", pf.top_weights(s, m), days))
                    signal[(other, h)] = (s, y)
        out[key] = periods(m, strategies, bench, kospi)
        for p in out[key]:
            a, b = pd.Timestamp(p["start"]), pd.Timestamp(p["end"])
            for r in p["rows"]:
                s, y = signal[(r["model"], r["horizon"])]
                r.update({"rank_ic": None, "icir": None, "rank_ic_t": None, "quintile_spread": None,
                          **pf.rank_ic(s.loc[a:b], y.loc[a:b], r["horizon"])})
    return out


def _tidy(table: list[dict]) -> list[dict]:
    def fix(x):
        if isinstance(x, dict):
            return {k: fix(v) for k, v in x.items()}
        return [fix(v) for v in x] if isinstance(x, list) else clean(x)
    return fix(table)


def _flat(view: str, table: list[dict]) -> list[dict]:
    return [{"view": view, "period": p["id"], **{k: v for k, v in r.items() if k != "costs"},
             **{f"{k}_cost{c * 1e4:.0f}bp": v for c, o in zip(pf.COSTS[1:], r["costs"][1:], strict=True)
                for k, v in o.items()}}
            for p in table for r in (*p["rows"], *({"model": "benchmark", **b} for b in p["benchmark"]))]


def write_page(page: dict, path: Path) -> None:
    """``path`` holds the first view; the others go to ``views/<id>.json`` beside it and load when chosen."""
    def dump(x: dict, to: Path) -> None:
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_text(json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
                      encoding="utf-8", newline="\n")
        print(f"{to}: {to.stat().st_size / 1e6:.2f} MB")
    first, *others = page["views"]
    dump({**page, "view_ids": [first, *others], "views": {first: page["views"][first]}}, path)
    for v in others:
        dump({"periods": page["views"][v]}, path.parent / "views" / f"{v}.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Quant-style evaluation and performance page data")
    ap.add_argument("--single", nargs="+", type=Path, required=True)
    ap.add_argument("--panel", nargs="*", type=Path, default=[])
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--page", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    pred, mans = _load([*a.single, *a.panel], "predictions.parquet")  # panel models forecast Samsung too
    clean_dir = a.data_root / "clean" / mans[0]["snapshot_version"]
    px = load_prices(clean_dir, mans[0]["p_start"])
    obs = pd.read_parquet(clean_dir / "observations.parquet", columns=["event_time", "column", "value"])
    obs = obs[obs["column"] == "index_kospi_close"]
    kospi = pd.Series(obs["value"].to_numpy(float), index=pd.DatetimeIndex(obs["event_time"])).sort_index()
    kospi = kospi[~kospi.index.duplicated()].reindex(px.index).ffill()
    views = {"samsung": single_stock(pred, px, kospi)}
    if a.panel:
        everyone, pm = _load(a.panel, "panel_predictions.parquet")
        name = pm[0]["panel"]["version"]
        views.update(panel_universes(everyone, a.data_root / "raw" / name,
                                     a.data_root / "clean" / name / "moves.parquet", px.index, kospi))
    a.out_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame([r for v, t in views.items() for r in _flat(v, t)]).to_csv(a.out_dir / "quant_metrics.csv", index=False)
    page = {"runs": [m["run_id"] for m in mans], "snapshot": mans[0]["snapshot_version"],
            "locked_from": mans[0]["p_start"], "costs": list(pf.COSTS), "start_capital": pf.START_CAPITAL,
            "views": {v: _tidy(t) for v, t in views.items()}}
    write_page(page, a.page)
    return 0


if __name__ == "__main__":
    sys.exit(main())
