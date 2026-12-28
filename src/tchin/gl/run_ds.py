"""DS-GL-CHIN (configs/ds_gl_chin.yaml): is the recent sensitivity to macro moves worth something?

    python -m src.tchin.gl.run_ds --time         one window with random labels: seconds only
    python -m src.tchin.gl.run_ds --synthetic    planted signal; the real run needs it
    python -m src.tchin.gl.run_ds                E2, E3, E4 on realized returns, gate 1 (99 stocks), Samsung

Research evaluation, not an order path. Finished windows are kept.
"""
# REQ: SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-04, SPEC-§8.1-07
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.tchin.evaluation import portfolio as pf
from src.tchin.evaluation.backtest import load_prices
from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.gl import own as ow
from src.tchin.gl import run as g1
from src.tchin.gl import sense as se
from src.tchin.gl.data import load
from src.tchin.gl.real3 import score
from src.tchin.hr.band import market, run
from src.tchin.hr.trade_precision import measure
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/ds_gl_chin.yaml"), Path("experiments/ds_gl_chin")
BASE = ("own", "macro", "index")
MODELS = {"E2": ((), None, True), "E3": (("sense",), None, True), "E4": (("sense", "product"), None, True), "E3_lag0": (("sense",), (0,), True),
          "E3_lag1": (("sense",), (1, 3, 5), True), "E2_macro": ((), None, False), "E3_macro": (("sense",), None, False), "E4_macro": (("sense", "product"), None, False)}
SAVED = Path("experiments/gl_chin4/artifacts/predictions.parquet")


def read_config() -> tuple[dict, dict, dict]:
    read = lambda p: yaml.safe_load(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    c = read(CONFIG)
    return c, read(c["base"]), read(c["target_from"])["target"]


class Setup:
    def __init__(self, d, c: dict, base: dict, target: dict):
        s, have, hs = d.store, list(base["targets"]["own"]["horizons"]), list(target["horizons"])
        self.d, self.c, self.base, self.hs = d, c, base, hs
        self.y = np.column_stack([s.y[:, have.index(h)] if h in have else ow.chained(s.y, s.start, have, (20, 5, 5)) for h in hs]).astype(float)
        self.mean = ow.past_mean(self.y, s.start, hs)
        self.unit = d.sd[:, None] * np.sqrt(np.asarray(hs, float))
        self.z = np.clip((self.y - self.mean) / self.unit, -5, 5)
        full = np.arange(len(s.day)) - s.start[s.stock] >= base["inputs"]["lookback"] - 1
        self.members, self.samsung = g1.members(d, base), full & (s.stock == s.target)
        self.inp = se.build(s, raw_series(d, c["inputs"]), d.sd, self.members | self.samsung, c["inputs"])
        self.day, self.member = s.day[self.inp.row], self.members[self.inp.row]

    def pick(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        kinds, lags, index = MODELS[name]
        names = list(self.c["inputs"]["index"])
        return (self.inp.columns(BASE, index, index_names=names), self.inp.columns(kinds, index, lags, names) if kinds else np.zeros(0, int))


def raw_series(d, inputs: dict) -> pd.DataFrame:
    cols = [*inputs["macro"].values(), *inputs["level"].values(), *inputs["index"].values()]
    man = json.loads(Path("data/manifests/s0_v4.json").read_text("utf-8"))
    f = pd.read_parquet("data/clean/s0_v4/dataset.parquet", columns=["trade_date", *cols]).set_index("trade_date")
    assert pd.Timestamp(man["p_start"]) > d.dates[-1]
    return f.reindex(d.dates).reset_index(drop=True)


def window(u: Setup, k: int, Z: np.ndarray, purges: list[int], names, device, shared: bool = True) -> tuple[np.ndarray, dict, dict]:
    """(positions of the test rows in u.inp.row, {model: [rows, L]}, log). ``Z`` [rows of u.inp, L]: labels in units of past volatility.
    ``shared``: the loss and the choice that allow for the shock of a day; False: the plain ones of the first try."""
    w, n, r, v4 = u.base["window"], len(u.d.dates), u.c["ridge"], u.c["loss"]["variances"]
    start = w["first_test"] + k * w["step"]
    end, first = min(start + w["step"], n), start - w["search"]
    masks = g1.label_masks(n, start, w["search"], purges)
    x = torch.as_tensor(u.inp.x[u.day < end], device=device)
    day, member = u.day[u.day < end], u.member[u.day < end]
    labels = Z[u.day < end]
    put = lambda a: torch.as_tensor(a, device=device, dtype=torch.float32)  # noqa: E731

    def data(part, q):
        v = labels[:, q]
        ok = member & masks[part][day, q] & np.isfinite(v)
        g = np.where(ok, 1 / np.maximum(np.bincount(day[ok], minlength=n), 1)[day], 0.0)
        if part != "search" and getattr(u, "time_weight", None):      # configs/fd_recency.yaml; the search year is never weighted
            g = g * u.time_weight(first if part == "fit" else start)[day]
        return put(np.where(ok, v, 0.0)), put(g / g.sum())

    D = torch.as_tensor(day, device=device)

    def fitted(z, part, q, note):
        y, g = data(part, q)
        if not shared:
            return se.gram(z, y, g), (1.0, 0.0)
        every = torch.as_tensor(member & masks[part][day, q] & np.isfinite(labels[:, q]), device=device)      # also days that a time weight drops
        own, common = se.fold_variances(z, y, D, every, u.pick("E2")[0], purges[q], v4["fold"], v4["alpha"], n)
        om = se.omega(own, common, torch.bincount(D[g > 0], minlength=n))
        note[f"{part}/{q}"] = {"own": own, "common": common, "omega": float(om[D[g > 0]].mean())}
        return se.gram(z, y, g, D, om), (own, common)

    cols, best, log = {m: u.pick(m) for m in names}, {}, {"variances": {}}
    z = se.scaled(x, torch.as_tensor(member & (day < first), device=device))
    for q in range(Z.shape[1]):
        (G, b, mx, my), split = fitted(z, "fit", q, log["variances"])
        v, gs = data("search", q)
        at = torch.nonzero(gs > 0)[:, 0]
        zs, v, gs = z[at], v[at].double(), gs[at].double()
        null = float((gs * v**2).sum())
        for m, (base, new) in cols.items():
            sol = se.solutions(G, b, base, new, r["alphas"], r["extra"])
            B = torch.stack([s[2] for s in sol], 1)
            f = my + zs.double() @ B - mx @ B
            loss = (gs[:, None] * (v[:, None] - f) ** 2).sum(0)
            i = se.choose(*se.day_errors(v[:, None] - f, D[at], *split), purges[q]) if shared else int(loss.argmin())
            best[m, q] = sol[i][:2]
            log[f"{m}/{q}"] = {"alpha": sol[i][0], "extra": sol[i][1], "search_gain": 1 - float(loss[i]) / null}
    z = se.scaled(x, torch.as_tensor(member & (day < start), device=device))
    test = np.flatnonzero(day >= start)
    zt, out = z[torch.as_tensor(test, device=device)].double(), {m: np.empty((len(test), Z.shape[1])) for m in names}
    for q in range(Z.shape[1]):
        (G, b, mx, my), _ = fitted(z, "refit", q, log["variances"])
        for m, (base, new) in cols.items():
            a, e = best[m, q]
            B = se.solutions(G, b, base, new, [a], [e])[0][2]
            out[m][:, q] = (my + zt @ B - mx @ B).cpu().numpy()
            if m == "E4":
                top = B.abs().argsort(descending=True)[:15].tolist()
                log[f"{m}/{q}"]["largest"] = {u.inp.name[i]: round(float(B[i]), 4) for i in top}
    return np.flatnonzero(u.day < end)[test], out, log


# ------------------------------------------------------------------ planted signal


def planted(u: Setup, signal: str, draw: int) -> tuple[np.ndarray, np.ndarray]:
    """([rows] label, [rows] planted part); means and sds from the days before the first test day."""
    y, s, n = u.c["synthetic"], u.d.store, len(u.d.dates)
    h, rng, share = y["horizon"], np.random.default_rng([draw, 2028]), y["common_noise"]
    ok = u.member & np.isfinite(u.z[u.inp.row, u.hs.index(h)])
    old = ok & (u.day < u.base["window"]["first_test"])
    e = np.cumsum(np.sqrt(1 - share) * rng.standard_normal((n + h, len(s.symbols))) + np.sqrt(share) * rng.standard_normal((n + h, 1)), 0)
    noise = ((e[h:] - e[:-h]) / np.sqrt(h))[u.day, s.stock[u.inp.row]]
    noise = noise / noise[old].std()
    if signal == "none":
        return np.where(ok, noise, np.nan), np.where(ok, 0.0, np.nan)
    v = np.nan_to_num(u.inp.x[:, u.inp.name.index({"sensitivity": "usd_krw_corr60_lag1_x_move5", "common": "usd_krw_move5"}[signal])].astype(float))
    lo, hi = np.quantile(v[old], [0.005, 0.995])
    v = np.clip(v, lo, hi)
    v = np.sqrt(y["rho"]) * (v - v[old].mean()) / v[old].std()
    return np.where(ok, v + np.sqrt(1 - y["rho"]) * noise, np.nan), np.where(ok, v, np.nan)


def synthetic(u: Setup, device) -> dict:
    y, rows, logs = u.c["synthetic"], [], {}
    cells = [(q, r) for q in y["draws"] for r in ("sensitivity", "none")] + [(q, "common") for q in y["common_draws"]]
    made = [planted(u, r, q) for q, r in cells]
    Z = np.column_stack([a for a, _ in made])
    for k in y["windows"]:
        at, out, logs[str(k)] = window(u, k, Z, [y["horizon"]] * len(cells), ("E2", "E3", "E4"), device)
        old, plain, logs[f"{k}_plain"] = window(u, k, Z, [y["horizon"]] * len(cells), ("E4",), device, shared=False)
        assert np.array_equal(at, old)
        out["E4_plain"] = plain["E4"]
        for q, (draw, signal) in enumerate(cells):
            v, s = Z[at, q], made[q][1][at]
            ok = np.isfinite(v)
            rows += [{"model": m, "draw": draw, "signal": signal, "window": k, "miss": ((s - f[:, q])[ok] ** 2).sum(), "s2": (s[ok] ** 2).sum(),
                      "f2": (f[ok, q] ** 2).sum(), "y2": (v[ok] ** 2).sum()} for m, f in out.items()]
    t = pd.DataFrame(rows)
    g = t.groupby(["signal", "model"])[["miss", "s2", "f2", "y2"]].sum()
    g["recovery"], g["size"] = np.where(g["s2"] > 0, 1 - g["miss"] / g["s2"].where(g["s2"] > 0), np.nan), g["f2"] / g["y2"]
    v = {"recovery": bool(g.loc[("sensitivity", "E4"), "recovery"] >= y["gates"]["recovery"]), "quiet": bool(g.loc[("none", "E4"), "size"] <= y["gates"]["quiet"]),
         "common": bool(g.loc[("common", "E4"), "recovery"] >= g.loc[("common", "E4_plain"), "recovery"] - y["gates"]["common_loss"])}
    v["passes"] = all(v.values())
    t.to_csv(OUT / "synthetic_windows.csv", index=False)
    g.to_csv(OUT / "synthetic.csv")
    mf.write_json(OUT / "synthetic.json", {"verdict": v, "logs": logs, **stamp(u)})
    print(g[["recovery", "size"]].round(5).to_string(), "\n", v)
    return v


# ------------------------------------------------------------------ realized returns


def stamp(u: Setup) -> dict:
    files = [Path("src/tchin/gl") / f for f in ("data.py", "own.py", "sense.py", "run_ds.py")]
    return {"written_at": mf.utc_now(), "config": u.c, "config_sha256": mf.sha256_lf(CONFIG), "columns": u.inp.name, "code_sha256": {f.as_posix(): mf.sha256_lf(f) for f in files},
            "last_day": str(u.d.dates[-1].date()), "environment": mf.environment(), **mf.git_info()}


def passed(file: Path, *keys: str) -> bool:
    """The step was run with these rules and passed."""
    if not file.exists():
        return False
    j = json.loads(file.read_text(encoding="utf-8"))
    v = j
    for k in keys:
        v = v[k]
    return bool(v) and j["config_sha256"] == mf.sha256_lf(CONFIG)


def day_losses(u: Setup, at: np.ndarray, F: dict, Z: np.ndarray, j: int) -> pd.DataFrame:
    """[day, models] mean squared error over the stocks of the day."""
    ok = u.member[at] & np.isfinite(Z[at, j])
    return pd.DataFrame({m: (Z[at, j] - f[:, j])[ok] ** 2 for m, f in F.items()} | {"past_mean": Z[at, j][ok] ** 2}).groupby(u.day[at][ok]).mean()


def compare(loss: pd.DataFrame, a: str, b: str, h: int, split: int, tests: int) -> dict:
    """How much smaller the error of ``a`` is, as a share of the error of ``b``; both halves; interval for ``tests`` comparisons."""
    e = (loss[b] - loss[a]) / loss[b].mean()
    lo, hi = block_bootstrap_ci(e.to_numpy(), max(20, h), n_boot=10000, alpha=0.05 / tests)
    early = loss.index < split
    return {"model": a, "against": b, "h": h, "gain": e.mean(), "lo": lo, "hi": hi, "first8": 1 - loss[a][early].mean() / loss[b][early].mean(),
            "last9": 1 - loss[a][~early].mean() / loss[b][~early].mean(), "days": len(e)}


def gate_1(t: pd.DataFrame, judged) -> list[str]:
    q = t[t["model"].isin(["E3", "E4"]) & (t["against"] == "E2") & t["h"].isin(judged)]
    q = q[(q["lo"] > 0) & (q["first8"] > 0) & (q["last9"] > 0)]
    return [f"{m} h{h}" for m, h in zip(q["model"], q["h"], strict=True)]


def forecasts(u: Setup, names, device, tag: str = "ridge") -> tuple[np.ndarray, dict, dict]:
    art, Z, at, parts, logs = OUT / "artifacts", u.z[u.inp.row], [], [], {}
    art.mkdir(parents=True, exist_ok=True)
    w = u.base["window"]
    for k in range(len(range(w["first_test"], len(u.d.dates), w["step"]))):
        npz, js = art / f"{tag}_{k:02d}.npz", art / f"{tag}_{k:02d}.json"
        if not js.exists():
            t = time.perf_counter()
            r, out, log = window(u, k, Z, u.hs, names, device)
            np.savez_compressed(npz, at=r, **out)
            js.write_text(json.dumps({"config": mf.sha256_lf(CONFIG), "logs": log, "seconds": time.perf_counter() - t}), encoding="utf-8")
            print("window", k, round(time.perf_counter() - t), "s", flush=True)
        logs[k], q = json.loads(js.read_text(encoding="utf-8")), np.load(npz)
        if logs[k]["config"] != mf.sha256_lf(CONFIG):
            raise SystemExit(f"{js} belongs to other rules")
        at.append(q["at"]), parts.append({m: q[m] for m in names})
    return np.concatenate(at), {m: np.concatenate([p[m] for p in parts]) for m in names}, logs


def samsung(u: Setup, at: np.ndarray, F: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(scores, money) on the days of the saved forecasts of R0 and GL-CHIN."""
    s, first = u.d.store, u.base["window"]["first_test"]
    split = first + 8 * u.base["window"]["step"]
    me = s.stock[u.inp.row[at]] == s.target
    row, day, old = u.inp.row[at][me], u.day[at][me], pd.read_parquet(SAVED)
    rows, cash = [], []
    for j, h in enumerate(u.hs):
        p = old[old["h"] == h].set_index("date").reindex(u.d.dates[day])
        y = u.y[row, j]
        both = np.isfinite(p["y"].to_numpy(float)) & np.isfinite(y)
        np.testing.assert_allclose(y[both], p["y"].to_numpy(float)[both], atol=1e-6)
        mu = {m: u.mean[row, j] + u.unit[row, j] * f[me, j] for m, f in F.items()} | {"past_mean": u.mean[row, j], "GL_CHIN": p["GSL"].to_numpy(float), "GL_G": p["G"].to_numpy(float)}
        if "R0" in p and p["R0"].notna().any():
            mu["R0"] = p["R0"].to_numpy(float)
        ok = both & np.all([np.isfinite(v) for v in mu.values()], axis=0)
        base = p["base"].to_numpy(float)
        for m, f in mu.items():
            q = {"model": m, "h": h, **score(y[ok], f[ok], base[ok], day[ok] < split)}
            if "R0" in mu and m != "R0":
                e = ((y - mu["R0"]) ** 2 - (y - f) ** 2)[ok] / ((y - base)[ok] ** 2).mean()
                q |= dict(zip(("vs_r0_lo", "vs_r0_hi"), block_bootstrap_ci(e, max(20, h)), strict=True)) | {"vs_r0": e.mean()}
            rows.append(q)
        if h == 1:
            px = load_prices(Path("data/clean/s0_v4"), str(u.c["locked_from"])).reindex(u.d.dates).iloc[first:]
            m, fill, y1 = market(px), px["open"].bfill().shift(-1).to_numpy(), np.full(len(px), np.nan)
            y1[day - first] = y
            for name, f in mu.items():
                a = np.full(len(px), np.nan)
                a[day - first] = np.where(np.isfinite(mu["R0"]), f, np.nan)
                pos = pf.positions(a, 0.003)
                b, e = pf.events(pos)
                cash.append({"model": name, "final_krw": pf.START_CAPITAL * run(m, pos, u.c["money"]["cost_per_side"])["equity"][-1], "buys": len(b), "sells": len(e), "held_share": pos.mean(), **measure(pos, y1, fill, u.c["money"]["cost_per_side"])})
            cash.append({"model": "hold", "final_krw": pf.START_CAPITAL * run(m, np.ones(len(px)), u.c["money"]["cost_per_side"])["equity"][-1]})
    return pd.DataFrame(rows), pd.DataFrame(cash)


def gate_2(t: pd.DataFrame, model: str, judged) -> list[int]:
    q = t.set_index(["model", "h"])
    return [h for h in judged if q.loc[(model, h), "r2"] > max(0, q.loc[("R0", h), "r2"]) and all(q.loc[(model, h), c] > q.loc[("R0", h), c] for c in ("r2_first8", "r2_last9"))]


def main(argv: list[str] | None = None) -> int:
    from src.tchin.models.baselines.deep import resolve_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    if not (a.time or a.synthetic) and not passed(OUT / "synthetic.json", "verdict", "passes"):
        print("the planted test did not pass with these rules; realized returns are not used")
        return 1
    c, base, target = read_config()
    device, t0 = resolve_device(), time.perf_counter()
    d, _ = load(base)
    assert d.dates[-1] < pd.Timestamp(c["locked_from"])  # REQ: SPEC-§8.1-04
    u = Setup(d, c, base, target)
    OUT.mkdir(parents=True, exist_ok=True)
    print("inputs", u.inp.x.shape, round(time.perf_counter() - t0), "s", flush=True)
    if a.time:
        rng = np.random.default_rng(99)
        Z = np.where(np.isfinite(u.z[u.inp.row]), rng.standard_normal((len(u.inp.row), len(u.hs))), np.nan)
        for k in (0, 16):
            t = time.perf_counter()
            window(u, k, Z, u.hs, tuple(MODELS), device)
            print("window", k, round(time.perf_counter() - t, 1), "s", flush=True)
        print(pd.DataFrame(u.inp.x, columns=u.inp.name).isna().mean().round(3).sort_values().tail(12).to_string())
        return 0
    if a.synthetic:
        synthetic(u, device)
        return 0
    at, F, logs = forecasts(u, tuple(MODELS), device)
    Z, judged = u.z[u.inp.row], c["judgement"]["horizons"]
    split, rows = base["window"]["first_test"] + 8 * base["window"]["step"], []
    for j, h in enumerate(u.hs):
        loss = day_losses(u, at, F, Z, j)
        pairs = [(m, "E2") for m in ("E3", "E4", "E3_lag0", "E3_lag1", "E2_macro")] + [("E3_macro", "E2_macro"), ("E4_macro", "E2_macro"), *((m, "past_mean") for m in ("E2", "E3", "E4"))]
        rows += [compare(loss, x, y, h, split, 6) for x, y in pairs]
    t = pd.DataFrame(rows)
    ok = gate_1(t, judged)
    scores, cash = samsung(u, at, F)
    two = {m: gate_2(scores, m, judged) for m in ("E2", "E3", "E4")}
    for name, table in {"stocks": t, "samsung": scores, "money": cash}.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    verdict = {"gate_1": bool(ok), "gate_1_where": ok, "samsung_horizons_over_r0": two}
    mf.write_json(OUT / "manifest.json", {"verdict": verdict, "logs": logs, **stamp(u)})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
    print(t.round(5).to_string(index=False), "\n", scores.round(4).to_string(index=False), "\n", cash.round(3).to_string(index=False), "\n", verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
