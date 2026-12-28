"""How to use many stocks for the own return of one stock (configs/fd_residual.yaml).

    python -m src.tchin.gl.run_fd --time         seconds only, random labels
    python -m src.tchin.gl.run_fd --synthetic    planted signals; decides which models are scored
    python -m src.tchin.gl.run_fd                realized returns: 99 stocks and Samsung, each judged on its own

Research evaluation, not an order path. Finished windows are kept.
"""
# REQ: SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-04, SPEC-§8.1-07, SPEC-§1.2-02
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tchin.gl import fd
from src.tchin.gl import own as ow
from src.tchin.gl import run as g1
from src.tchin.gl import run_ds as ds
from src.tchin.gl import sense as se
from src.tchin.gl.data import load
from src.tchin.ra import run as rr
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/fd_residual.yaml"), Path("experiments/fd_residual")
PART, RESID = ("A", "B", "B_plain", "B_lgbm"), ("C", "C_plain", "C_lgbm")
RIDGE = {"A": "A", "B": "B", "B_plain": "B_plain", "C": "B", "C_plain": "B_plain", "E2": "E2"}
CODE = [Path("src/tchin/gl") / f for f in ("data.py", "own.py", "sense.py", "run_ds.py", "fd.py", "run_fd.py")]


def read_config() -> tuple[dict, dict, dict, dict]:
    read = lambda p: yaml.safe_load(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    c = read(CONFIG)
    return c, read(c["base"]), read(c["target_from"])["target"] | {"horizons": c["horizons"]}, read(c["inputs_from"])


class Setup(ds.Setup):
    """Labels in units of past volatility, on the rows of the members and of Samsung (``inp.row``) and on all rows of the store."""

    def __init__(self, d, c: dict, base: dict, target: dict, given: dict):
        super().__init__(d, given, base, target)
        self.rule, s, n = c, d.store, len(d.dates)
        x, roll, calendar = ds.raw_series(d, given["inputs"]), se.Rolling(s.start), se.Rolling(np.array([0, n]))
        self.kospi = x[given["inputs"]["index"]["kospi"]].to_numpy(float)
        self.ret = s.own[f"{se.P}_close__ret"].to_numpy(float)
        # KOSPI: the same past mean and the same past volatility as a stock
        self.ym = fd.forward_sum(self.kospi, self.hs)
        self.mm = ow.past_mean(self.ym, np.array([0, n]), self.hs)
        sd = pd.Series(self.kospi).rolling(base["targets"]["own"]["vol_days"], min_periods=40).std().to_numpy()
        self.um = np.maximum(sd, base["targets"]["own"]["vol_floor"])[:, None] * np.sqrt(np.asarray(self.hs, float))
        self.zm = np.clip((self.ym - self.mm) / self.um, -5, 5)
        b = c["parts"]["beta"]
        beta = roll.moments(self.ret, self.kospi[s.day], b["days"], b["min_share"])[1]
        self.beta = np.where(np.isfinite(beta), beta, b["missing"])
        self.b = self.beta[:, None] * self.um[s.day] / self.unit       # what one unit of the KOSPI label is worth in the units of the stock
        self.b = np.where(np.isfinite(self.b), self.b, 0.0)            # no volatility yet: such a row has no label either
        self.zu = np.clip(fd.split(self.y, self.mean, self.beta, self.ym[s.day], self.mm[s.day]) / self.unit, -5, 5)
        raw = {**given["inputs"]["macro"], **given["inputs"]["level"], **given["inputs"]["index"]}
        self.day_x = np.column_stack([calendar.mean(x[q].to_numpy(float), w) for q in raw.values() for w in given["inputs"]["move_windows"]])
        self._state_products(c["inputs"]["state_products"], given["inputs"])

    def _state_products(self, p: dict, given: dict) -> None:
        i, add, name, series = self.inp, [], [], []
        for state, center in p["state"].items():
            v = i.x[:, i.name.index(state)] - center
            for q in [*given["macro"], *given["index"]]:
                for w in p["move_windows"]:
                    add.append(v * i.x[:, i.name.index(f"{q}_move{w}")]), name.append(f"{state}_x_{q}_move{w}"), series.append(q)
        k = len(add)
        self.inp = se.Inputs(i.row, np.column_stack([i.x, *add]).astype(np.float32), [*i.name, *name], np.concatenate([i.kind, np.repeat("state", k)]),
                             np.concatenate([i.series, series]), np.concatenate([i.lag, np.full(k, -1)]))

    def pick(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        at = lambda kinds: np.flatnonzero(np.isin(self.inp.kind, kinds))  # noqa: E731
        if name == "E2":
            return at(["own", "macro", "index"]), np.zeros(0, int)
        first, second = self.rule["inputs"]["sets"][RIDGE[name]]
        return at(first), at(second)

    @property
    def trained(self) -> np.ndarray:
        """Stocks that are a training member in some year."""
        return np.unique(self.d.store.stock[self.members])


def r0_forecasts(u: Setup, Y: np.ndarray, hs, stocks, workers: int = 12, more: np.ndarray | None = None) -> np.ndarray:
    """[N, L] R0 forecast of each stock at its store rows; ``Y`` [N, L]; ``more`` [N, k] further inputs."""
    s, n, w, own_mask = u.d.store, len(u.d.dates), u.base["window"], f"{se.P}_close__ret__mask"
    f = pd.read_parquet("data/clean/s0_v4/dataset.parquet", columns=["trade_date", *(c + q for c in ("index_sox_close__ret", "index_kospi_close__ret") for q in ("", "__mask"))])
    f = f.set_index("trade_date").reindex(u.d.dates)
    seen = {c: np.where(f[c + "__mask"].to_numpy(float) > 0, np.nan, f[c].to_numpy(float)) for c in ("index_sox_close__ret", "index_kospi_close__ret")}
    r = np.where(s.own[own_mask].to_numpy(float) > 0, np.nan, u.ret) if own_mask in s.own else u.ret
    grid, X, Q, at = fd.r0_grid(n, w["first_test"], 5, w["step"], rr.load_config(Path(u.rule["r0_from"]))), [], [], []
    for i in stocks:
        rows = np.arange(s.start[i], s.start[i + 1])
        a, y = np.full(n, np.nan), np.full((n, Y.shape[1]), np.nan)
        a[s.day[rows]], y[s.day[rows]] = r[rows], Y[rows]
        x = fd.r0_inputs(a, seen)
        if more is not None:
            wide = np.full((n, more.shape[1]), np.nan)
            wide[s.day[rows]] = more[rows]
            x = np.column_stack([x, wide])
        X.append(x), Q.append(y), at.append(rows)
    out = np.full(Y.shape, np.nan)
    for rows, g in zip(at, fd.each_r0(grid, X, Q, hs, workers), strict=True):
        out[rows] = g[s.day[rows]]
    return out


def residual_label(u: Setup, z: np.ndarray, r0: np.ndarray) -> np.ndarray:
    """[rows of inp, L] label minus the R0 forecast (both in units of past volatility), only on the days that R0 forecast before they came."""
    w = u.base["window"]
    row = u.inp.row
    return np.where((u.day >= w["first_test"] - 3 * w["step"])[:, None], np.clip(z[row] - r0[row], -5, 5), np.nan)


def bounds(u: Setup, k: int) -> tuple[int, int]:
    w = u.base["window"]
    a = w["first_test"] + k * w["step"]
    return a, min(a + w["step"], len(u.d.dates))


def window(u: Setup, k: int, Zu: np.ndarray, Zc: np.ndarray, Zm: np.ndarray, purges: list[int], device, names) -> tuple[dict, dict]:
    """{model: [rows, L]}, "at", "kospi" [rows, L] of the days of window k; A and B: the stock part, C: the part to add to R0."""
    start, end = bounds(u, k)
    masks, cfg, out, log = g1.label_masks(len(u.d.dates), start, u.base["window"]["search"], purges), u.rule["lgbm"], {}, {}
    at = np.flatnonzero((u.day >= start) & (u.day < end))
    out["at"] = at
    if k >= 0:
        days, L = np.arange(start, end), Zu.shape[1]
        m = [fd.market_ridge(u.day_x, Zm[:, q], masks, q, days, u.c["ridge"]["alphas"]) for q in range(L)]
        out["kospi"] = np.column_stack([f[u.day[at] - start] for f, _ in m])
        log["kospi_alpha"] = [a for _, a in m]
    for Z, kind, boosted in ((Zu, PART, "B_lgbm"), (Zc, RESID, "C_lgbm")):
        if k < 0 and kind is PART:
            continue
        ridges = tuple(m for m in kind if m in names and not m.endswith("lgbm"))
        if ridges:
            r, f, info = ds.window(u, k, Z, purges, ridges, device)
            assert np.array_equal(r, at)
            out, log = out | f, log | {f"{m}": v for m, v in info.items() if m != "variances"} | {f"variances_{kind[0]}": info["variances"]}
        if boosted in names:
            col = np.concatenate(u.pick("B_plain"))
            x = u.inp.x[:, col]
            got = [fd.boosted(x, Z[:, q], u.day, u.member, masks, q, at, u.base["models"]["lgbm"], cfg["trees"], u.rule["seed"]) for q in range(Z.shape[1])]
            out[boosted], log[f"{boosted}_trees"] = np.column_stack([f for f, _ in got]), [t for _, t in got]
    return out, log


def shrink(u: Setup, parts: dict[int, dict], Zc: np.ndarray, purges, name: str, by_stock: bool = False) -> tuple[dict[int, np.ndarray], dict]:
    """{window: alpha x g}: alpha from all earlier windows held in ``parts``."""
    s, out, log = u.d.store, {}, {}
    count, target = len(s.symbols), s.target
    stock = s.stock[u.inp.row]
    for k in sorted(parts):
        if k < 0:
            continue
        start, _ = bounds(u, k)
        old = [j for j in parts if j < k]
        at = np.concatenate([parts[j]["at"] for j in old])
        g, here = np.concatenate([parts[j][name] for j in old]), parts[k][name]
        f = np.empty(here.shape)
        for q, h in enumerate(purges):
            e = Zc[at, q]
            ok = np.isfinite(e) & (u.day[at] + h < start)
            m = ok & u.member[at]
            a = fd.common_alpha(e[m], g[m, q], u.day[at[m]], h)
            log[f"{k}/{q}"] = {"alpha": a}
            if by_stock:
                each, v = fd.stock_alphas(e[ok], g[ok, q], stock[at[ok]], h, a, count, u.rule["residual"]["p6_min_days"], np.arange(count) != target)
                log[f"{k}/{q}"] |= {"spread": v, "samsung": float(each[target])}
                a = each[stock[parts[k]["at"]]]
            f[:, q] = a * here[:, q]
        out[k] = f
    return out, log


# ------------------------------------------------------------------ planted signals


def planted(u: Setup, signal: str, draw: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(label [N], planted part [N], KOSPI label [n]) for the 5-day horizon on every row of the store."""
    y, s, n = u.rule["synthetic"], u.d.store, len(u.d.dates)
    h, rng = y["horizon"], np.random.default_rng([draw, 2029])
    j = u.hs.index(h)
    sums = lambda e: (np.cumsum(e, 0)[h:] - np.cumsum(e, 0)[:-h]) / np.sqrt(h)  # noqa: E731
    zm = sums(rng.standard_normal(n + h))
    own = sums(rng.standard_normal((n + h, len(s.symbols))))[s.day, s.stock]
    b, ok = u.b[:, j], np.isfinite(u.z[:, j])
    old = ok & u.members & (s.day < u.base["window"]["first_test"])
    noise = b * zm[s.day] + own
    part = np.zeros(len(b))
    if signal != "none":
        fx, day_fx = u.fx_move[s.day], None
        if signal == "own":
            v = u.ret5
        elif signal == "reaction":
            v = u.fx_corr * fx
        else:
            day_fx = np.nan_to_num(u.fx_move)
            lo, hi = np.quantile(day_fx[: u.base["window"]["first_test"]], [0.005, 0.995])
            day_fx = np.clip(day_fx, lo, hi) - np.clip(day_fx, lo, hi)[: u.base["window"]["first_test"]].mean()
            v = b * day_fx[s.day]
        if signal != "market":
            v = np.nan_to_num(v)
            v = np.clip(v, *np.quantile(v[old], [0.005, 0.995]))
            v = v - v[old].mean()
        size = np.sqrt(y["rho"] / (1 - y["rho"])) * noise[old].std() / v[old].std()
        part = size * v
        if signal == "market":
            zm = zm + size * day_fx
    return np.where(ok, noise + part, np.nan), np.where(ok, part, np.nan), np.where(np.isfinite(u.ym[:, j]), zm, np.nan)


def signals_ready(u: Setup) -> None:
    s, g = u.d.store, u.c["inputs"]
    x = ds.raw_series(u.d, g)[g["macro"]["usd_krw"]].to_numpy(float)
    roll = se.Rolling(s.start)
    u.fx_move = se.Rolling(np.array([0, len(x)])).mean(x, 5)
    u.fx_corr = roll.moments(u.ret, np.concatenate([[np.nan], x[:-1]])[s.day], 60, g["sensitivity"]["min_share"])[0]
    u.ret5 = roll.mean(u.ret, 5) * np.sqrt(5) / u.d.sd


def synthetic(u: Setup, device, names) -> dict:
    y = u.rule["synthetic"]
    signals_ready(u)
    cells = [(q, r) for q in y["draws"] for r in (*y["signals"], "none")]
    made = [planted(u, r, q) for q, r in cells]
    z, part, Zm = (np.column_stack([m[i] for m in made]) for i in range(3))
    purges, j, t = [y["horizon"]] * len(cells), u.hs.index(y["horizon"]), time.perf_counter()
    r0 = np.nan_to_num(r0_forecasts(u, z, purges, u.trained))
    print("R0 of each stock", round(time.perf_counter() - t), "s", flush=True)
    row = u.inp.row
    Zu, Zc = (z - u.b[:, [j]] * Zm[u.d.store.day])[row], residual_label(u, z, r0)
    parts, logs = {}, {}
    for k in sorted({q for w in y["windows"] for q in (w - 1, w)}):
        t = time.perf_counter()
        warm = k not in y["windows"]
        parts[k], logs[str(k)] = window(u, k, Zu, Zc, Zm, purges, device, [m for m in names if not (warm and m in PART)])
        print("window", k, round(time.perf_counter() - t), "s", flush=True)
    F, extra = {}, {}
    for m in [q for q in RESID if q in names]:
        F[m] = shrink(u, {k: parts[k] for k in parts}, Zc, purges, m)[0]
    rows = []
    for k in y["windows"]:
        at = parts[k]["at"]
        kospi = u.b[row[at]][:, [j]] * parts[k]["kospi"]
        f = {m: kospi + parts[k][m] for m in PART if m in names} | {m: F[m][k] for m in F}
        extra = {m + "_with_R0": r0[row[at]] + F[m][k] for m in F} | {"R0": r0[row[at]]}
        for q, (draw, signal) in enumerate(cells):
            v, s = z[row[at], q], part[row[at], q]
            ok = np.isfinite(v) & u.member[at]
            rows += [{"model": m, "draw": draw, "signal": signal, "window": k, "miss": ((s - a[:, q])[ok] ** 2).sum(), "s2": (s[ok] ** 2).sum(),
                      "f2": (a[ok, q] ** 2).sum(), "y2": (v[ok] ** 2).sum()} for m, a in {**f, **extra}.items()]
    t = pd.DataFrame(rows)
    g = t.groupby(["signal", "model"])[["miss", "s2", "f2", "y2"]].sum()
    g["recovery"], g["size"] = np.where(g["s2"] > 0, 1 - g["miss"] / g["s2"].where(g["s2"] > 0), np.nan), g["f2"] / g["y2"]
    gates, ok = y["gates"], {}
    for m in names:
        ok[m] = {"quiet": bool(g.loc[("none", m), "size"] <= gates["quiet"])}
        if m in gates["recovery_of"] or m.endswith("chin"):
            ok[m]["recovery"] = bool(g.loc[(gates["signal"], m), "recovery"] >= gates["recovery"])
    v = {"gates": ok, "scored": [m for m in names if all(ok[m].values())]}
    t.to_csv(OUT / "synthetic_windows.csv", index=False)
    g.to_csv(OUT / "synthetic.csv")
    mf.write_json(OUT / "synthetic.json", {"verdict": v, "logs": logs, **stamp(u)})
    print(g[["recovery", "size"]].round(5).unstack(0).to_string(), "\n", v)
    return v


# ------------------------------------------------------------------ realized returns


def stamp(u: Setup) -> dict:
    return {"written_at": mf.utc_now(), "config": u.rule, "config_sha256": mf.sha256_lf(CONFIG), "columns": u.inp.name, "code_sha256": {f.as_posix(): mf.sha256_lf(f) for f in CODE},
            "last_day": str(u.d.dates[-1].date()), "environment": mf.environment(), **mf.git_info()}


def kept(file: Path, make):
    """The arrays of ``file``, computed once for these rules."""
    key = mf.sha256_lf(CONFIG)
    js = file.with_suffix(".json")
    if not js.exists():
        t = time.perf_counter()
        a, log = make()
        np.savez_compressed(file, **a)
        js.write_text(json.dumps({"config": key, "log": log, "seconds": time.perf_counter() - t}), encoding="utf-8")
        print(file.stem, round(time.perf_counter() - t), "s", flush=True)
    j = json.loads(js.read_text(encoding="utf-8"))
    if j["config"] != key:
        raise SystemExit(f"{js} belongs to other rules")
    q = np.load(file)
    return {k: q[k] for k in q.files}, j["log"]


def forecasts(u: Setup, names, device) -> tuple[np.ndarray, dict, dict]:
    """(rows of inp, {model: [rows, H] forecast in units of past volatility, past mean = 0}, logs) for windows 0-16."""
    art, s = OUT / "artifacts", u.d.store
    art.mkdir(parents=True, exist_ok=True)
    who = np.append(u.trained, s.target)
    r0 = kept(art / "r0.npz", lambda: ({"mu": r0_forecasts(u, u.y, u.hs, who)}, {}))[0]["mu"]
    r0 = np.where(np.isfinite(r0), (r0 - u.mean) / u.unit, 0.0)     # the past mean where R0 has too few labels
    row, last = u.inp.row, (len(u.d.dates) - 1 - u.base["window"]["first_test"]) // u.base["window"]["step"]
    Zu, Zc, parts, logs = u.zu[row], residual_label(u, (u.y - u.mean) / u.unit, r0), {}, {}
    for k in range(-1, last + 1):
        parts[k], logs[k] = kept(art / f"window_{k:02d}.npz", lambda: window(u, k, Zu, Zc, u.zm, u.hs, device, names))  # noqa: B023
    ks = range(last + 1)
    at = np.concatenate([parts[k]["at"] for k in ks])
    F = {"R0": r0[row[at]]}
    kospi = np.concatenate([parts[k]["kospi"] for k in ks])
    F |= {m: u.b[row[at]] * kospi + np.concatenate([parts[k][m] for k in ks]) for m in PART if m in names}
    F["KOSPI_only"] = u.b[row[at]] * kospi
    for m in [q for q in RESID if q in names]:
        f, logs[f"alpha_{m}"] = shrink(u, parts, Zc, u.hs, m)
        F[m] = F["R0"] + np.concatenate([f[k] for k in ks])
    if "C" in names:
        f, logs["alpha_P6"] = shrink(u, parts, Zc, u.hs, "C", by_stock=True)
        F["P6"] = F["R0"] + np.concatenate([f[k] for k in ks])
    return at, F, logs


def saved_e2(u: Setup, at: np.ndarray) -> np.ndarray:
    """The pooled ridge of the test before, on the same rows; reported only."""
    files = sorted(Path("experiments/ds_gl_chin/artifacts").glob("ridge_*.npz"))
    hs = json.loads(Path("experiments/ds_gl_chin/manifest.json").read_text(encoding="utf-8"))["config"]
    order = list(yaml.safe_load(Path(hs["target_from"]).read_text(encoding="utf-8"))["target"]["horizons"])
    q = [np.load(f) for f in files]
    assert np.array_equal(np.concatenate([a["at"] for a in q]), at)
    return np.concatenate([a["E2"] for a in q])[:, [order.index(h) for h in u.hs]]


def stocks_pass(t: pd.DataFrame, model: str) -> list[int]:
    a, b = (t[(t["model"] == model) & (t["against"] == r)].set_index("h") for r in ("R0", "past_mean"))
    return [int(h) for h in a.index if a.loc[h, "lo"] > 0 and a.loc[h, "first8"] > 0 and a.loc[h, "last9"] > 0 and b.loc[h, "gain"] > 0]


def chin_starts(t: pd.DataFrame, names) -> list[str]:
    q = t[(t["gain"] > 0) & (t["first8"] > 0) & (t["last9"] > 0)]
    return [f"{a} < {b} h{h}" for a, b, h in zip(q["model"], q["against"], q["h"], strict=True) if b.endswith("_plain") and a[0] == b[0] and a in names]


def main(argv: list[str] | None = None) -> int:
    from src.tchin.models.baselines.deep import resolve_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    c, base, target, given = read_config()
    names = (*PART, *RESID)
    if not (a.time or a.synthetic):
        j = json.loads((OUT / "synthetic.json").read_text(encoding="utf-8")) if (OUT / "synthetic.json").exists() else {}
        if j.get("config_sha256") != mf.sha256_lf(CONFIG):
            print("the planted test has not been run with these rules; realized returns are not used")
            return 1
        names = tuple(j["verdict"]["scored"])
    device, t0 = resolve_device(), time.perf_counter()
    d, _ = load(base)
    assert d.dates[-1] < pd.Timestamp(c["locked_from"])  # REQ: SPEC-§8.1-04
    u = Setup(d, c, base, target, given)
    OUT.mkdir(parents=True, exist_ok=True)
    print("inputs", u.inp.x.shape, "stocks", len(u.trained), round(time.perf_counter() - t0), "s", flush=True)
    if a.time:
        rng = np.random.default_rng(99)
        z = np.where(np.isfinite(u.z), rng.standard_normal(u.z.shape), np.nan)
        t = time.perf_counter()
        r0_forecasts(u, z, u.hs, u.trained[:48])
        print("R0 of 48 stocks, 3 labels", round(time.perf_counter() - t, 1), "s", flush=True)
        Z = z[u.inp.row]
        for k in (0, 16):
            for some in (("A", "B", "B_plain", "C", "C_plain"), ("B_lgbm",)):
                t = time.perf_counter()
                window(u, k, Z, np.where(u.day[:, None] >= 1159, Z, np.nan), rng.standard_normal(u.zm.shape), u.hs, device, some)
                print("window", k, some, round(time.perf_counter() - t, 1), "s", flush=True)
        return 0
    if a.synthetic:
        synthetic(u, device, names)
        return 0
    at, F, logs = forecasts(u, names, device)
    F["E2"] = saved_e2(u, at)
    split, rows, Z = base["window"]["first_test"] + 8 * base["window"]["step"], [], u.z[u.inp.row]
    shown = [m for m in F if m != "R0"]
    for j, h in enumerate(u.hs):
        loss = ds.day_losses(u, at, F, Z, j)
        pairs = [(m, q) for m in shown for q in ("R0", "past_mean")] + [("R0", "past_mean")]
        pairs += [(x, y) for x, y in (("B", "A"), ("B", "B_plain"), ("B_lgbm", "B_plain"), ("C", "C_plain"), ("C_lgbm", "C_plain"), ("P6", "C"), ("B", "E2")) if x in F and y in F]
        rows += [ds.compare(loss, x, y, h, split, c["judgement"]["tests"]) for x, y in pairs]
    t = pd.DataFrame(rows)
    scores, cash = ds.samsung(u, at, {m: f for m, f in F.items() if m != "R0"})
    me = d.store.stock[u.inp.row[at]] == d.store.target
    old = pd.read_parquet(ds.SAVED)
    gap = 0.0
    for j, h in enumerate(u.hs):   # the per-stock procedure gives the saved R0 of Samsung
        r = old[old["h"] == h].set_index("date")["R0"].reindex(d.dates[u.day[at[me]]]).to_numpy(float)
        gap = max(gap, float(np.nanmax(np.abs(u.mean[u.inp.row[at[me]], j] + u.unit[u.inp.row[at[me]], j] * F["R0"][me, j] - r))))
    judged = [m for m in shown if m not in ("E2", "KOSPI_only")]
    verdict = {"stocks": {m: stocks_pass(t, m) for m in judged}, "samsung": {m: ds.gate_2(scores, m, u.hs) for m in judged}, "chin_starts": chin_starts(t, names), "samsung_r0_gap": gap}
    for name, table in {"stocks": t, "samsung": scores, "money": cash}.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    np.savez_compressed(OUT / "artifacts" / "final.npz", at=at, **F)
    mf.write_json(OUT / "manifest.json", {"verdict": verdict, "logs": {str(k): v for k, v in logs.items()}, "scored": list(names), **stamp(u)})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
    print(t.round(5).to_string(index=False), "\n", scores.round(4).to_string(index=False), "\n", cash.round(3).to_string(index=False), "\n", json.dumps(verdict, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
