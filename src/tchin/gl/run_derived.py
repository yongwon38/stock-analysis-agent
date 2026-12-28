"""Static and Temporal GL-CHIN on 40 derived variables (configs/gl_chin_derived.yaml).

    python -m src.tchin.gl.run_derived --time         seconds of two windows, random labels
    python -m src.tchin.gl.run_derived --synthetic    planted signals
    python -m src.tchin.gl.run_derived                realized returns, Samsung

Research evaluation, not an order path. Finished windows are kept.
"""
# REQ: SPEC-§1.2-06, SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-04
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml

from src.tchin.gl import chin40 as ch
from src.tchin.gl import derived as dv
from src.tchin.gl import own as ow
from src.tchin.gl import run as g1
from src.tchin.gl import run_ds as ds
from src.tchin.gl import run_full as fu
from src.tchin.gl import sense as se
from src.tchin.gl.data import load
from src.tchin.gl.run_recency import day_weights
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/gl_chin_derived.yaml"), Path("experiments/gl_chin_derived")
MAIN, STEPS = "F4", ("G", "GS", "GSL")
CODE = [Path("src/tchin/gl") / f for f in ("derived.py", "chin40.py", "run_derived.py", "sense.py", "own.py", "compact.py")]


def read(p) -> dict:
    return yaml.safe_load(Path(p).read_text(encoding="utf-8"))


class Setup:
    """Rows: every day of the stocks that are ever a member, and of Samsung; rows of a stock are consecutive days."""

    def __init__(self, rule: dict, given: dict, base: dict):
        d, _ = load(base)
        assert d.dates[-1] < pd.Timestamp(given["locked_from"])  # REQ: SPEC-§8.1-04
        s, hs = d.store, list(rule["horizons"])
        have = list(base["targets"]["own"]["horizons"])
        self.rule, self.c, self.base, self.hs, self.d = rule, given, base, hs, d
        self.y = np.column_stack([s.y[:, have.index(h)] for h in hs]).astype(float)
        self.mean = ow.past_mean(self.y, s.start, hs)
        self.unit = d.sd[:, None] * np.sqrt(np.asarray(hs, float))
        z = np.clip((self.y - self.mean) / self.unit, -5, 5)
        lookback = base["inputs"]["lookback"]
        assert lookback >= rule["encoder"]["days"]
        full = np.arange(len(s.day)) - s.start[s.stock] >= lookback - 1
        member, samsung = g1.members(d, base), full & (s.stock == s.target)
        assert not (member & samsung).any()
        code = pd.read_parquet(Path(base["raw"]) / "candidates.parquet").set_index("symbol")["industry"].reindex(s.symbols)
        chips = code.isin(read("configs/gl_chin4.yaml")["adapters"]["sector"]["codes"]).to_numpy()
        stocks = np.union1d(np.unique(s.stock[member]), [s.target])
        row = np.flatnonzero(np.isin(s.stock, stocks))
        self.inp = SimpleNamespace(row=row)
        self.day, self.z, self.member, self.samsung = s.day[row], z[row], member[row], samsung[row]
        self.chip = self.member & chips[s.stock[row]]
        self.stock = s.stock[row]
        start = np.concatenate([[0], np.flatnonzero(np.diff(self.stock)) + 1, [len(row)]])
        assert len(start) == len(stocks) + 1 and all((np.diff(self.day[a:b]) == 1).all() for a, b in zip(start[:-1], start[1:], strict=True))
        i = given["inputs"]
        raw = ds.raw_series(d, i)
        lv = pd.read_parquet("data/clean/s0_v4/dataset.parquet", columns=["trade_date", "fx_usd_krw_close", *dv.YIELDS.values()]).set_index("trade_date").reindex(d.dates).reset_index(drop=True)
        change = pd.DataFrame({k: raw[c].to_numpy(float) for k, c in {**i["macro"], **i["index"]}.items()})
        self.filled = {}
        for k, c in dv.YIELDS.items():
            new = dv.yield_changes(change[k].to_numpy(), lv[c].to_numpy(float))
            self.filled[k] = int((np.isfinite(new) & ~np.isfinite(change[k])).sum())
            change[k] = new
        level = pd.DataFrame({"vix": raw[i["level"]["vix_level"]], "usd_krw": lv["fx_usd_krw_close"], **{k: lv[c] for k, c in dv.YIELDS.items()}})
        self.parts, x = dv.variables(s.own.iloc[row].reset_index(drop=True), d.sd[row], start, self.day, change, level, hs, rule["inputs"]["days"])
        self.names = list(x[hs[0]])
        self.x = {h: np.column_stack([v[n] for n in self.names]).astype(np.float32) for h, v in x.items()}
        self.time = day_weights(len(d.dates), {"half_life": rule["global"]["half_life"]})

    def columns(self, name: str) -> list[int]:
        return [self.names.index(n) for part in self.rule["sets"][name] for n in self.parts[part]]


def bounds(u: Setup, k: int) -> tuple[int, int]:
    w = u.base["window"]
    a = w["first_test"] + k * w["step"]
    return a, min(a + w["step"], len(u.d.dates))


class Problem:
    """One window, one horizon, one label: the parts "fit" and "refit" with the common loss."""

    def __init__(self, u: Setup, k: int, h: int, label: np.ndarray, device):
        start, end = bounds(u, k)
        n, search, v = len(u.d.dates), u.base["window"]["search"], u.c["loss"]["variances"]
        self.u, self.h, self.start, self.device = u, h, start, device
        self.first = {"fit": start - search, "refit": start}
        masks = g1.label_masks(n, start, search, [h])
        self.near = np.flatnonzero(u.day < end)                        # whole histories, for the 60 days before each row
        self.use = np.flatnonzero((u.member | u.samsung)[self.near])   # rows held; numbers into ``near``
        self.row = self.near[self.use]
        self.day, member, self.label = u.day[self.row], u.member[self.row], label[self.row]
        ok = np.isfinite(self.label)
        self.D = torch.as_tensor(self.day, device=device)
        self.Y = torch.as_tensor(np.where(ok, self.label, 0.0), device=device, dtype=torch.float32)
        self.mask = {p: ok & member & masks[p][self.day, 0] for p in masks}
        self.own_past = {who: np.flatnonzero(ok & masks["refit"][self.day, 0] & a[self.row]) for who, a in (("sector", u.chip), ("local", u.samsung))}
        self.x, self.part, self.split, self.log = {}, {}, {}, {}
        base = u.columns(MAIN)
        for p in ("fit", "refit"):
            m, t = self.mask[p], u.time(self.first[p])[self.day]
            g = np.where(m, t / np.maximum(np.bincount(self.day[m], minlength=n), 1)[self.day], 0.0)
            used = torch.as_tensor(m, device=device)
            z = self.scaled(p, base)[torch.as_tensor(self.use, device=device)]
            own, common = se.fold_variances(z, self.Y, self.D, used, np.arange(len(base)), h, v["fold"], v["alpha"], n)
            self.split[p] = own, common
            om = se.omega(own, common, torch.bincount(self.D[used], minlength=n))
            self.part[p] = ch.Part(self.Y, torch.as_tensor(g / g.sum(), device=device, dtype=torch.float32), self.D, om.float(), h)
            self.log[p] = {"own": own, "common": common, "rows": int(m.sum()), "days": int(len(np.unique(self.day[m])))}
        self.at = torch.as_tensor(np.flatnonzero(self.mask["search"]), device=device)

    def scaled(self, p: str, cols: list[int]) -> torch.Tensor:
        """[near, all variables] scaled on the rows of the part."""
        if p not in self.x:
            fit = np.zeros(len(self.near), bool)
            fit[self.use[self.mask[p]]] = True
            self.x[p] = se.scaled(torch.as_tensor(self.u.x[self.h][self.near], device=self.device), torch.as_tensor(fit, device=self.device))
        return self.x[p][:, cols]

    def fit(self, cols: list[int], paired: bool, temporal: bool) -> dict:
        """{"static": result, "temporal": result}; penalties, encoder and "past mean" are chosen on the search days, then all is fitted again with them."""
        g, h, e, dev = self.u.rule["global"], self.h, self.u.rule["encoder"], self.device
        l1, fr = g["l1"], g["l2_over_smallest_that_gives_no_pair"] if paired else [1.0]
        c, splines, used = len(cols), e["basis"]["lag_splines"], torch.as_tensor(self.use, device=dev)
        pairs = torch.triu_indices(c, c, 1, device=dev) if paired else torch.zeros((2, 0), dtype=torch.long, device=dev)
        y, day = self.Y[self.at].double(), self.D[self.at]
        pick = lambda E: se.choose(*se.day_errors(E, day, *self.split["fit"]), h)  # noqa: E731

        def solved(p, z, a, f):
            G, b, m, my, noise = ch.moments(z, pairs, self.part[p])
            q, info = ch.solve(G, b, noise, c, a, f)
            return q.flatten(1), m, my, info

        def begin(p):
            x, fit = self.scaled(p, cols), torch.as_tensor(self.mask[p], device=dev)
            phi, W = None, ch.first_weights(c, 1 + splines, dev)
            if temporal:
                every = torch.zeros(len(self.near), dtype=torch.bool, device=dev)
                every[used[fit]] = True
                phi = ch.paths(x, e["days"], splines, every)[used]
            return phi, W, ch.encode(x[used][:, :, None], W[:, :1], fit), fit

        def learn(p, phi, W, z, fit, B, part, a, f, share):
            moved = []
            for _ in range(e["rounds"]):
                W, k = ch.improve(phi, W, z, B, pairs, self.part[p], fit, share)
                moved.append(k)
                z = ch.encode(phi, W, fit)
                q, *part = solved(p, z, [a], [f])
                B = q[:, 0]
            return W, z, B, part, moved

        errors = lambda z, B, m, my: y[:, None] - self.predict(z, pairs, B, m, my, self.at)  # noqa: E731
        phi, W, z, fit = begin("fit")
        B, *part = solved("fit", z, l1, fr)
        E = errors(z, B, *part[:2])
        best = pick(E)
        a, f = l1[best // len(fr)], fr[best % len(fr)]
        tried, none = [E[:, [best]]], y[:, None]
        zero, shares = {"static": pick(torch.cat([none, E], 1)) == 0}, {"static": 1.0}
        if temporal:
            grid = e["penalty_over_smallest_that_moves_no_encoder"]
            for s in grid:
                _, zs, Bs, ps, _ = learn("fit", phi, W, z, fit, B[:, best], part, a, f, s)
                tried.append(errors(zs, Bs[:, None], *ps[:2]))
            E = torch.cat(tried, 1)
            zero["temporal"], shares["temporal"] = pick(torch.cat([none, E], 1)) == 0, [1.0, *grid][pick(E)]
        gain = [1 - float((q**2).mean() / (y**2).mean()) for q in tried]
        phi, W, z, fit = begin("refit")
        B, *part = solved("refit", z, [a], [f])
        out = {}
        for kind, s in shares.items():
            Wk, zk, Bk, pk, moved = learn("refit", phi, W, z, fit, B[:, 0], part, a, f, s) if s < 1 else (W, z, B[:, 0], part, [])
            r = out[kind] = self.layers(cols, zk, pairs, Bk, *pk[:2], zero[kind])
            r["log"] |= {"l1": a, "l2_fraction": f, "past_mean": bool(zero[kind]), "encoder_share": s, "encoders_moved": moved, "search_gain": gain, "solver": pk[2], "loss": self.log["refit"],
                         "encoder": dict(zip([self.u.names[j] for j in cols], Wk.cpu().numpy().round(4).tolist(), strict=True)) if s < 1 else None}
        return out

    def predict(self, z, pairs, B, m, my, at) -> torch.Tensor:
        """[at, candidates]"""
        return torch.cat([my + (ch.design(z[c], pairs).double() - m) @ B for c in at.split(ch.CHUNK)])

    def layers(self, cols, z, pairs, B, m, my, zero: bool) -> dict:
        """Forecasts of the test rows after Global, + Sector, + Local. Where Global forecasts the past mean, the corrections start from zero."""
        c = len(cols)
        keep = torch.nonzero(B[c:])[:, 0]
        at = np.flatnonzero(self.day >= self.start)
        name = [self.u.names[j] for j in cols]
        name += [f"{name[i]} x {name[j]}" for i, j in pairs[:, keep].T.tolist()]
        coef = torch.cat([B[:c], B[c:][keep]]) * (0.0 if zero else 1.0)
        mean = torch.cat([m[:c], m[c:][keep]])
        base = 0.0 if zero else float(my)
        x = lambda q: (ch.design(z[torch.as_tensor(q, device=self.device)], pairs[:, keep]).double() - mean).cpu().numpy()  # noqa: E731
        co, time = coef.cpu().numpy(), self.u.time(self.start)
        total = np.concatenate([[base], co])
        table, log = {"Global": total.copy()}, {}
        xt = np.column_stack([np.ones(len(at)), x(at)])
        out = {"G": xt @ total}
        for who, step, rows in (("sector", "GS", (self.u.chip | self.u.samsung)[self.row[at]]), ("local", "GSL", self.u.samsung[self.row[at]])):
            q = self.own_past[who]
            v = x(q)
            delta, log[who] = ch.correction(v, self.label[q] - total[0] - v @ total[1:], self.day[q], time[self.day[q]], self.h)
            total, table[who] = total + delta, delta
            out[step] = np.where(rows, xt @ total, out["G" if step == "GS" else "GS"])
        table["final"] = total
        return {"at": self.row[at], "f": out, "table": {"name": ["intercept", *name], **{k: v.round(6).tolist() for k, v in table.items()}},
                "log": log | {"pairs": int(len(keep)), "pair_names": name[c:]}}


def models(u: Setup, p: Problem, sets) -> dict[str, dict]:
    out = {}
    for s in sets:
        r = p.fit(u.columns(s), True, s == u.rule["models"]["temporal"])
        out |= {f"{kind}_{s}": v for kind, v in r.items()}
    out[f"linear_{MAIN}"] = p.fit(u.columns(MAIN), False, False)["static"]
    return out


# ------------------------------------------------------------------ planted signals


def planted(u: Setup, signal: str, draw: int) -> tuple[np.ndarray, np.ndarray]:
    """([rows] label, [rows] planted part), Samsung included with the same effect; means and sds from the days before the first test day."""
    y, n = u.rule["synthetic"], len(u.d.dates)
    h, share, rng = 5, y["common_noise"], np.random.default_rng([draw, 2028])
    ok = (u.member | u.samsung) & np.isfinite(u.z[:, u.hs.index(h)])
    old = ok & u.member & (u.day < u.base["window"]["first_test"])
    e = np.cumsum(np.sqrt(1 - share) * rng.standard_normal((n + h, len(u.d.store.symbols))) + np.sqrt(share) * rng.standard_normal((n + h, 1)), 0)
    noise = ((e[h:] - e[:-h]) / np.sqrt(h))[u.day, u.stock]
    noise = noise / noise[old].std()
    if signal == "none":
        return np.where(ok, noise, np.nan), np.where(ok, 0.0, np.nan)
    x = u.x[h].astype(float)
    if signal == "single":
        v = x[:, u.names.index("gap5")]
    elif signal == "pair":
        v = x[:, u.names.index("sens_usd_krw")] * x[:, u.names.index("shock_usd_krw")]
    else:
        q = np.nan_to_num(x[:, u.names.index("volume60")])
        c = np.concatenate([[0.0], np.cumsum(q)])
        t = np.arange(len(q))
        v = (c[np.maximum(t - 4, 0)] - c[np.maximum(t - 19, 0)]) / 15        # days t-19 .. t-5
    v = np.nan_to_num(v)
    v = np.clip(v, *np.quantile(v[old], [0.005, 0.995]))
    v = np.sqrt(y["rho"]) * (v - v[old].mean()) / v[old].std()
    return np.where(ok, v + np.sqrt(1 - y["rho"]) * noise, np.nan), np.where(ok, v, np.nan)


def synthetic(u: Setup, device) -> None:
    y, rows, logs = u.rule["synthetic"], [], {}
    for signal in y["signals"]:
        for draw in y["draws"]:
            label, truth = planted(u, signal, draw)
            for k in y["windows"]:
                t = time.perf_counter()
                for m, r in models(u, Problem(u, k, 5, label, device), [MAIN]).items():
                    logs[f"{signal}/{draw}/{k}/{m}"] = r["log"]
                    v, s = label[r["at"]], truth[r["at"]]
                    for who, on, step in (("99 stocks", u.member, "G"), ("Samsung", u.samsung, "G"), ("Samsung", u.samsung, "GSL")):
                        ok, f = np.isfinite(v) & on[r["at"]], r["f"][step]
                        rows.append({"signal": signal, "model": m, "on": who, "step": step, "draw": draw, "window": k, "miss": ((s - f)[ok] ** 2).sum(), "s2": (s[ok] ** 2).sum(),
                                     "f2": (f[ok] ** 2).sum(), "y2": (v[ok] ** 2).sum()})
                print(signal, draw, k, round(time.perf_counter() - t, 1), "s", flush=True)
    t = pd.DataFrame(rows)
    g = t.groupby(["signal", "on", "step", "model"])[["miss", "s2", "f2", "y2"]].sum()
    g["recovery"], g["size"] = np.where(g["s2"] > 0, 1 - g["miss"] / g["s2"].where(g["s2"] > 0), np.nan), g["f2"] / g["y2"]
    t.to_csv(OUT / "synthetic_windows.csv", index=False)
    g.to_csv(OUT / "synthetic.csv")
    w, at = y["wanted"], lambda s, m, c: float(g.loc[(s, "99 stocks", "G", m), c])
    v = {m: {"single": at("single", m, "recovery") >= w["single"], "pair": at("pair", m, "recovery") >= w["pair"], "quiet": at("none", m, "size") <= w["quiet"]} for m in ("static_F4", "temporal_F4")}
    mf.write_json(OUT / "synthetic.json", {"verdict": v, "logs": logs, **stamp(u)})
    print(g[["recovery", "size"]].round(4).to_string(), "\n", v)


# ------------------------------------------------------------------ realized returns


def stamp(u: Setup) -> dict:
    return {"written_at": mf.utc_now(), "config": u.rule, "config_sha256": mf.sha256_lf(CONFIG), "code_sha256": {f.as_posix(): mf.sha256_lf(f) for f in CODE}, "variables": u.parts,
            "yield_changes_filled": u.filled, "last_day": str(u.d.dates[-1].date()), "environment": mf.environment(), **mf.git_info()}


def forecasts(u: Setup, device) -> tuple[np.ndarray, dict, dict]:
    art, w = OUT / "artifacts", u.base["window"]
    art.mkdir(parents=True, exist_ok=True)
    at, parts, logs, sets = [], [], {}, list(u.rule["models"]["static"])
    for k in range(len(range(w["first_test"], len(u.d.dates), w["step"]))):
        npz, js = art / f"window_{k:02d}.npz", art / f"window_{k:02d}.json"
        if not js.exists():
            t, F, log = time.perf_counter(), {}, {}
            for j, h in enumerate(u.hs):
                for m, r in models(u, Problem(u, k, h, u.z[:, j], device), sets).items():
                    F |= {f"{m}/{s}/{h}": v for s, v in r["f"].items()}
                    log[f"{m}/{h}"], rows = {"log": r["log"], "table": r["table"]}, r["at"]
            np.savez_compressed(npz, at=rows, **F)
            js.write_text(json.dumps({"config": mf.sha256_lf(CONFIG), "models": log, "seconds": time.perf_counter() - t}), encoding="utf-8")
            print("window", k, round(time.perf_counter() - t), "s", flush=True)
        logs[k], q = json.loads(js.read_text(encoding="utf-8")), np.load(npz)
        if logs[k]["config"] != mf.sha256_lf(CONFIG):
            raise SystemExit(f"{js} belongs to other rules")
        names = sorted({n.rsplit("/", 1)[0] for n in q.files if n != "at"})
        at.append(q["at"]), parts.append({n: np.column_stack([q[f"{n}/{h}"] for h in u.hs]) for n in names})
    return np.concatenate(at), {n: np.concatenate([p[n] for p in parts]) for n in parts[0]}, logs


def main(argv: list[str] | None = None) -> int:
    from src.tchin.models.baselines.deep import resolve_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    rule = read(CONFIG)
    given = read(rule["given"])
    base = fu.full_base(read(fu.CONFIG), read(given["base"]))
    device, t0 = resolve_device(), time.perf_counter()
    u = Setup(rule, given, base)
    OUT.mkdir(parents=True, exist_ok=True)
    print("rows", len(u.day), "members", int(u.member.sum()), "Samsung", int(u.samsung.sum()), {s: len(u.columns(s)) for s in rule["sets"]}, "yields filled", u.filled, round(time.perf_counter() - t0), "s", flush=True)
    if a.time:
        used = u.member | u.samsung
        print(pd.DataFrame(u.x[5][used], columns=u.names).agg(["mean", "std", "min", "max", lambda v: v.isna().mean()]).T.round(3).to_string())
        noise = np.where(np.isfinite(u.z[:, 1]), np.random.default_rng(99).standard_normal(len(u.day)), np.nan)
        for k in (0, 16):
            t = time.perf_counter()
            r = models(u, Problem(u, k, 5, noise, device), list(rule["models"]["static"]))
            print("window", k, round(time.perf_counter() - t, 1), "s", {m: (v["log"]["pairs"], v["log"]["encoder_share"], v["log"]["solver"]) for m, v in r.items()}, flush=True)
        if device.type == "cuda":
            print("GPU GiB", round(torch.cuda.max_memory_allocated() / 2**30, 1))
        return 0
    if a.synthetic:
        synthetic(u, device)
        return 0
    if not (OUT / "synthetic.json").exists():
        print("run the planted test first")
        return 1
    at, F, _ = forecasts(u, device)
    scores, cash = ds.samsung(u, at, F)
    passes = {m: ds.gate_2(scores, m, rule["horizons"]) for m in F}
    scores.to_csv(OUT / "samsung.csv", index=False), cash.to_csv(OUT / "money.csv", index=False)
    planted_ok = json.loads((OUT / "synthetic.json").read_text(encoding="utf-8"))["verdict"]
    mf.write_json(OUT / "result.json", {"passing_horizons": passes, "planted": planted_ok, **stamp(u)})
    print(scores.set_index(["h", "model"])[["r2", "r2_first8", "r2_last9", "up_precision", "down_precision", "vs_r0", "vs_r0_lo", "vs_r0_hi"]].sort_index().round(4).to_string())
    print(cash[["model", "final_krw", "buys", "sells", "held_share"]].round(3).to_string(), "\n", passes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
