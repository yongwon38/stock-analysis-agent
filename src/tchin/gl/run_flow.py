"""Foreign and institution flows added to R0, E2, B and C with the structure held fixed (configs/flow_panel.yaml).

    python -m src.tchin.gl.run_flow --check    the collected files against the prices already held
    python -m src.tchin.gl.run_flow            the comparison; needs the finished windows of run_fd

Research evaluation, not an order path.
"""
# REQ: SPEC-§1.1-01, PAPER-§2.1-08, SPEC-§1.2-02, SPEC-§1.2-05, SPEC-§8.1-01, SPEC-§8.1-02
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tchin.gl import run_ds as ds
from src.tchin.gl import run_fd as rf
from src.tchin.gl import sense as se
from src.tchin.gl.data import load
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/flow_panel.yaml"), Path("experiments/flow_panel")
WHO = {"foreign": "frgn", "inst": "orgn"}
FEATURES = [f"{w}_{k}" for w in WHO for k in ("net1", "net5", "net20", "change5")]
MORE = "+flow"


def features(raw: pd.DataFrame, dates: pd.DatetimeIndex, first: str, lag: int) -> np.ndarray:
    """[n days, 8] on the KRX days ``dates``; row t uses flows up to day t - lag. Net amounts are in million KRW, the traded amount in KRW."""
    f = raw.set_index(pd.to_datetime(raw["stck_bsop_date"])).sort_index().drop(columns="stck_bsop_date").apply(pd.to_numeric, errors="coerce")
    f = f[f.index >= first].reindex(dates)
    total, out = f["acml_tr_pbmn"] / 1e6, []
    for k in WHO.values():
        net, share = f[f"{k}_ntby_tr_pbmn"], {}
        for w in (1, 5, 20):
            den = total.rolling(w, min_periods=w).sum()
            share[w] = net.rolling(w, min_periods=w).sum() / den.where(den > 0)
        out += [share[1], share[5], share[20], share[5] - share[5].shift(5)]
    return pd.concat(out, axis=1).shift(lag).to_numpy(float)


def raw_file(c: dict, symbol: str) -> Path:
    return Path(c["source"]["samsung"]) if symbol == "005930" else Path(c["source"]["raw"]) / f"{symbol}.parquet"


class Setup(rf.Setup):
    def __init__(self, c: dict, *args):
        super().__init__(*args)
        s, dates, last = self.d.store, self.d.dates, pd.Timestamp(self.rule["locked_from"])
        self.flow = np.full((len(s.day), len(FEATURES)), np.nan)
        for i in np.append(self.trained, s.target):
            file = raw_file(c, s.symbols[i])
            if not file.exists():
                continue
            raw = pd.read_parquet(file)
            raw = raw[pd.to_datetime(raw["stck_bsop_date"]) < last]      # REQ: SPEC-§8.1-04 (the file of Samsung is longer)
            if len(raw):
                rows = np.arange(s.start[i], s.start[i + 1])
                self.flow[rows] = features(raw, dates, str(c["source"]["first"]), c["lag_days"])[s.day[rows]]
        i = self.inp
        x5 = self.flow[i.row][:, [FEATURES.index(f"{w}_net5") for w in WHO]] * i.x[:, [i.name.index("ret5")]]
        k = len(FEATURES) + len(WHO)
        self.inp = se.Inputs(i.row, np.column_stack([i.x, self.flow[i.row], x5]).astype(np.float32), [*i.name, *FEATURES, *(f"{w}_net5_x_ret5" for w in WHO)],
                             np.concatenate([i.kind, np.repeat("flow", k)]), np.concatenate([i.series, np.repeat("", k)]), np.concatenate([i.lag, np.full(k, -1)]))

    def pick(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        first, second = super().pick(name.removesuffix(MORE))
        return (first, np.concatenate([second, np.flatnonzero(self.inp.kind == "flow")])) if name.endswith(MORE) else (first, second)


def r0_with_flows(u: Setup, hs) -> np.ndarray:
    s = u.d.store
    ret5 = se.Rolling(s.start).mean(u.ret, 5) * np.sqrt(5) / u.d.sd
    more = np.column_stack([u.flow, *(u.flow[:, FEATURES.index(f"{w}_net5")] * ret5 for w in WHO)])
    return rf.r0_forecasts(u, u.y, hs, np.append(u.trained, s.target), more=more)


def check(u: Setup, c: dict) -> pd.DataFrame:
    """Per stock: days, share of training rows with flows, agreement of the day's price move and volume with the prices already held."""
    s, rows = u.d.store, []
    member = np.bincount(s.stock[u.members], minlength=len(s.symbols))
    have = np.bincount(s.stock[u.members & np.isfinite(u.flow[:, FEATURES.index("foreign_net5")])], minlength=len(s.symbols))
    late = np.bincount(s.stock[u.members & (u.d.dates[s.day] >= pd.Timestamp("2005-12-01"))], minlength=len(s.symbols))
    for i in np.append(u.trained, s.target):
        q = {"symbol": s.symbols[i], "member_rows": int(member[i]), "member_rows_since_200512": int(late[i]), "with_flow": int(have[i]), "days": 0}
        file = raw_file(c, s.symbols[i])
        if file.exists() and len(raw := pd.read_parquet(file)):
            f = raw.set_index(pd.to_datetime(raw["stck_bsop_date"])).sort_index()
            f = f[(f.index >= str(c["source"]["first"])) & (f.index <= u.d.dates[-1])]
            r = np.log(pd.to_numeric(f["stck_clpr"]).where(lambda v: v > 0)).reindex(u.d.dates).diff()
            at = np.arange(s.start[i], s.start[i + 1])
            a, b = r.to_numpy()[s.day[at]], u.ret[at]
            m = np.isfinite(a) & np.isfinite(b)
            q |= {"days": len(f), "first": str(f.index[0].date()), "last": str(f.index[-1].date()), "same_move": float((np.abs(a - b)[m] < 0.002).mean()) if m.any() else np.nan,
                  "correlation_of_moves": float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 2 else np.nan}
        rows.append(q)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    from src.tchin.models.baselines.deep import resolve_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    c, (rule, base, target, given) = yaml.safe_load(CONFIG.read_text(encoding="utf-8")), rf.read_config()
    d, _ = load(base)
    assert d.dates[-1] < pd.Timestamp(rule["locked_from"])  # REQ: SPEC-§8.1-04
    u, device = Setup(c, d, rule, base, target, given), resolve_device()
    art, w = OUT / "artifacts", base["window"]
    art.mkdir(parents=True, exist_ok=True)
    q = check(u, c)
    q.to_csv(OUT / "coverage.csv", index=False)
    print("stocks", len(q), "without a file or empty", int((q["days"] == 0).sum()), "training rows since 2005-12 with flows", round(q["with_flow"].sum() / q["member_rows_since_200512"].sum(), 4))
    print(q[["same_move", "correlation_of_moves"]].describe().round(4).to_string(), "\n", q[(q["same_move"] < 0.9) | (q["days"] == 0)].to_string(index=False), flush=True)
    if a.check:
        return 0
    key = {"flow": mf.sha256_lf(CONFIG), "structure": mf.sha256_lf(rf.CONFIG), "raw": {f.name: f.stat().st_size for f in sorted(Path(c["source"]["raw"]).glob("*.parquet"))}}

    def kept(name: str, make):
        npz, js = art / f"{name}.npz", art / f"{name}.json"
        if not js.exists():
            t = time.perf_counter()
            out, log = make()
            np.savez_compressed(npz, **out)
            js.write_text(json.dumps({"key": key, "log": log}), encoding="utf-8")
            print(name, round(time.perf_counter() - t), "s", flush=True)
        j = json.loads(js.read_text(encoding="utf-8"))
        if j["key"] != key:
            raise SystemExit(f"{js} belongs to other rules or data")
        z = np.load(npz)
        return {k: z[k] for k in z.files}, j["log"]

    old = lambda n: rf.kept(rf.OUT / "artifacts" / n, lambda: (_ for _ in ()).throw(SystemExit("run_fd first")))[0]  # noqa: E731
    scale = lambda mu: np.where(np.isfinite(mu), (mu - u.mean) / u.unit, 0.0)  # noqa: E731
    r0 = scale(old("r0.npz")["mu"])
    r0_flow = scale(kept("r0_flow", lambda: ({"mu": r0_with_flows(u, u.hs)}, {}))[0]["mu"])
    row, last = u.inp.row, (len(d.dates) - 1 - w["first_test"]) // w["step"]
    Zc, parts, logs = rf.residual_label(u, (u.y - u.mean) / u.unit, r0), {}, {}

    def one(k):
        out, log = {}, {}
        for Z, names in ((u.z[row], ("E2", "E2" + MORE)), (u.zu[row], ("B", "B" + MORE)), (Zc, ("C", "C" + MORE))):
            if k < 0 and names[0] != "C":
                continue
            out["at"], f, info = ds.window(u, k, Z, u.hs, names, device)
            out, log = out | f, log | {m: v for m, v in info.items() if m != "variances"}
        return out, log

    for k in range(-1, last + 1):
        parts[k], logs[k] = kept(f"window_{k:02d}", lambda: one(k))  # noqa: B023
    first_window = c["windows"][0]
    ks = range(first_window, last + 1)
    at = np.concatenate([parts[k]["at"] for k in ks])
    kospi = u.b[row[at]] * np.concatenate([old(f"window_{k:02d}.npz")["kospi"] for k in ks])
    F = {"R0_same": r0[row[at]], "R0" + MORE: r0_flow[row[at]]}
    for m in ("E2", "E2" + MORE):
        F[m] = np.concatenate([parts[k][m] for k in ks])
    for m in ("B", "B" + MORE):
        F[m] = kospi + np.concatenate([parts[k][m] for k in ks])
    for m in ("C", "C" + MORE):
        f, logs[f"alpha_{m}"] = rf.shrink(u, parts, Zc, u.hs, m)
        F[m] = r0[row[at]] + np.concatenate([f[k] for k in ks])
    v = copy.copy(u)
    v.base = base | {"window": w | {"first_test": w["first_test"] + first_window * w["step"]}}      # the money and the halves start with the first compared window
    split, rows, plain = v.base["window"]["first_test"] + 8 * w["step"], [], {"R0": "R0_same", "E2": "E2", "B": "B", "C": "C"}
    for j, h in enumerate(u.hs):
        loss = ds.day_losses(u, at, F, u.z[row], j)
        rows += [ds.compare(loss, m + MORE, p, h, split, c["judgement"]["tests"]) for m, p in plain.items()]
        rows += [ds.compare(loss, m, "past_mean", h, split, c["judgement"]["tests"]) for m in F]
    t = pd.DataFrame(rows)
    scores, cash = ds.samsung(v, at, F)
    g = t[~(t["against"] == "past_mean") & (t["lo"] > 0) & (t["first8"] > 0) & (t["last9"] > 0)]
    q2 = scores.set_index(["model", "h"])
    ok = {m: {str(h): {"r2_gain": float(q2.loc[(m + MORE, h), "r2"] - q2.loc[(p, h), "r2"]),
                       "both_halves": bool(all(q2.loc[(m + MORE, h), x] > q2.loc[(p, h), x] for x in ("r2_first8", "r2_last9")))} for h in u.hs} for m, p in plain.items()}
    verdict = {"stocks": [f"{m} h{h}" for m, h in zip(g["model"], g["h"], strict=True)], "samsung": ok}
    for name, table in {"stocks": t, "samsung": scores, "money": cash}.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    mf.write_json(OUT / "manifest.json", {"verdict": verdict, "logs": {str(k): x for k, x in logs.items()}, "key": key, "flow_config": c,
                                          "samsung_flow_sha256": mf.sha256_file(Path(c["source"]["samsung"])), "flow_code_sha256": mf.sha256_lf(Path("src/tchin/gl/run_flow.py")), **rf.stamp(u)})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
    print(t.round(5).to_string(index=False), "\n", scores.round(4).to_string(index=False), "\n", cash.round(3).to_string(index=False), "\n", json.dumps(verdict, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
