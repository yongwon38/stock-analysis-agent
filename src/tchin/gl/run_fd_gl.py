"""FD-GL-CHIN (configs/fd_gl_chin.yaml).

    python -m src.tchin.gl.run_fd_gl --check       saved forecasts, units and look-ahead on the real rows
    python -m src.tchin.gl.run_fd_gl --time        seconds of two windows, random labels
    python -m src.tchin.gl.run_fd_gl --one         M1, M2 on realized returns
    python -m src.tchin.gl.run_fd_gl --planted 1   planted signals for M1 to M4       (2: M5, M6)
    python -m src.tchin.gl.run_fd_gl --real 1      M3 and the market on realized returns (2: M5, M6), only after the planted test

Research evaluation, not an order path. Finished windows are kept.
"""
# REQ: SPEC-§1.2-02, SPEC-§1.2-06, SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-04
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

from experiments.gl_chin_diagnosis import diagnose as dg
from src.tchin.gl import chin40 as ch
from src.tchin.gl import fd
from src.tchin.gl import fd_gl as fg
from src.tchin.gl import own as ow
from src.tchin.gl import run as g1
from src.tchin.gl import run_derived as rd
from src.tchin.gl import run_ds as ds
from src.tchin.gl import run_fd as rf
from src.tchin.gl import sense as se
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/fd_gl_chin.yaml"), Path("experiments/fd_gl_chin")
ART, WINDOWS = OUT / "artifacts", range(17)
CODE = [Path("src/tchin/gl") / f for f in ("fd_gl.py", "run_fd_gl.py", "chin40.py", "run_derived.py", "sense.py", "fd.py", "own.py")]
WAYS = ("A", "B")


# ------------------------------------------------------------------ rows and labels


def kospi_parts(kospi: np.ndarray, hs, vol_days: int, floor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[n days, H] (future log return, its past mean, unit) of KOSPI; the definitions of run_fd.Setup."""
    ym = fd.forward_sum(kospi, hs)
    sd = pd.Series(kospi).rolling(vol_days, min_periods=40).std().to_numpy()
    return ym, ow.past_mean(ym, np.array([0, len(kospi)]), hs), np.maximum(sd, floor)[:, None] * np.sqrt(np.asarray(hs, float))


def past_beta(ret: np.ndarray, kospi: np.ndarray, start: np.ndarray, b: dict) -> np.ndarray:
    beta = se.Rolling(start).moments(ret, kospi, b["days"], b["min_share"])[1]
    return np.where(np.isfinite(beta), beta, b["missing"])


class Setup:
    """Everything on the rows of run_derived.Setup (stocks that are ever a member, and Samsung)."""

    def __init__(self, device, u: rd.Setup | None = None):
        self.rule, self.dev = rd.read(CONFIG), device
        self.u = u = u or dg.setup()
        assert str(u.d.dates[-1].date()) == str(self.rule["last_day"])  # REQ: SPEC-§8.1-04
        c, given, s, row, t = rd.read(self.rule["market"]), u.c["inputs"], u.d.store, u.inp.row, u.base["targets"]["own"]
        self.fd_rule, self.alphas = c, list(u.c["ridge"]["alphas"])
        x, calendar = ds.raw_series(u.d, given), se.Rolling(np.array([0, len(u.d.dates)]))
        self.kospi, self.ret = x[given["index"]["kospi"]].to_numpy(float), s.own[f"{se.P}_close__ret"].to_numpy(float)
        self.ym, self.mm, self.um = kospi_parts(self.kospi, u.hs, t["vol_days"], t["vol_floor"])
        self.zm = np.clip((self.ym - self.mm) / self.um, -5, 5)
        self.beta = past_beta(self.ret, self.kospi[s.day], s.start, c["parts"]["beta"])[row]
        self.y, self.mean, self.unit = u.y[row], u.mean[row], u.unit[row]
        b = self.beta[:, None] * self.um[u.day] / self.unit
        self.b = np.where(np.isfinite(b), b, 0.0)
        self.zu = np.clip(fd.split(self.y, self.mean, self.beta, self.ym[u.day], self.mm[u.day]) / self.unit, -5, 5)
        raw = {**given["macro"], **given["level"], **given["index"]}
        self.day_x = np.column_stack([calendar.mean(x[q].to_numpy(float), w) for q in raw.values() for w in given["move_windows"]])
        self.day_names = [f"{q}_{w}" for q in raw for w in given["move_windows"]]
        mu = np.load(self.rule["r0"])["mu"]
        assert mu.shape == u.y.shape
        self.r0 = np.where(np.isfinite(mu[row]), mu[row], self.mean)                # the past mean where R0 has too few labels, as in run_fd
        self.oof = u.base["window"]["first_test"] - 3 * u.base["window"]["step"]    # first day that R0 forecast before it came
        self.ze = np.where((u.day >= self.oof)[:, None], np.clip((self.y - self.r0) / self.unit, -5, 5), np.nan)
        groups = {k: v for k, v in self.rule["partial_pooling"]["groups"].items() if isinstance(v, list)}
        self.L = fg.Layout.build(u.names, u.f4, u.market, dg.SHOCKS, groups, device)
        self.n_group = len(groups)                                                  # pairs = n_group, intercept = n_group + 1
        code = pd.read_parquet(Path(u.base["raw"]) / "candidates.parquet").set_index("symbol")["industry"].reindex(s.symbols)
        assert code.iloc[np.unique(u.stock)].notna().all()
        self.sector, names = pd.factorize(code)
        self.n_sector = int(self.sector.max()) + 2                                  # the last one: the electric and electronic stocks, for Samsung
        self.sector[s.target] = self.n_sector - 1
        self.sector_names = [*names, "Samsung"]


# ------------------------------------------------------------------ one label, one window


class Fitted:
    """GLS cross products of the 36 held columns and 288 pairs for both parts; the columns of M1 and M2 are subsets of them."""

    def __init__(self, P: rd.Problem, L: fg.Layout):
        self.P, self.L, self.z, self.mo = P, L, {}, {}
        for p in ("fit", "refit"):
            self.z[p] = dg.inputs(P, p, L.cols)
            self.mo[p] = ch.moments(self.z[p], L.pairs, P.part[p])
        g = P.u.rule["global"]
        self.l1, self.fr = list(g["l1"]), list(g["l2_over_smallest_that_gives_no_pair"])

    def penalty(self, i: int) -> tuple[float, float]:
        return self.l1[i // len(self.fr)], self.fr[i % len(self.fr)]

    def sub(self, p: str, name: str):
        i = self.L.sets[name]
        G, b, _, _, noise = self.mo[p]
        return G[i][:, i], b[i], noise[i]

    def x(self, p: str, name: str, at: torch.Tensor) -> torch.Tensor:
        i = self.L.sets[name]
        return torch.cat([ch.design(self.z[p][c], self.L.pairs)[:, i].double() - self.mo[p][2][i] for c in at.split(ch.CHUNK)])

    def predict(self, p: str, name: str, B: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.mo[p][3] + self.x(p, name, c) @ B for c in at.split(ch.CHUNK)])

    def search(self, name: str) -> dict:
        """Daily errors [days, 1 + 48] on the validation year and the choice of the existing rule."""
        P = self.P
        B = ch.solve(*self.sub("fit", name), self.L.n_main, self.l1, self.fr)[0].flatten(1)
        y, day = P.Y[P.at].double(), P.D[P.at]
        E = torch.cat([y[:, None], y[:, None] - self.predict("fit", name, B, P.at)], 1)
        plain, adj = se.day_errors(E, day, *P.split["fit"])
        return {"best": se.choose(plain[:, 1:], adj[:, 1:], P.h), "zero": bool(se.choose(plain, adj, P.h) == 0), "curve": plain.cpu().numpy()}

    def forecast(self, name: str, best: int, zero: bool) -> tuple[np.ndarray, dict]:
        a, f = self.penalty(best)
        m = self.L.n_main
        B = ch.solve(*self.sub("refit", name), m, [a], [f])[0][:, 0]
        on = torch.nonzero(B[m:, 0])[:, 0]
        names = [self.L.names[i] for i in self.L.sets[name][m:][on].tolist()]
        out = self.predict("refit", name, B, torch.as_tensor(dg.test_rows(self.P), device=self.P.device))[:, 0].cpu().numpy() * (0.0 if zero else 1.0)
        return out, {"ridge": a, "fraction": f, "past_mean": zero, "pairs": names}


# ------------------------------------------------------------------ M5


class Pooled:
    """Global + Sector + stock with one strength per group, on the label of M3."""

    def __init__(self, s: Setup, F: Fitted):
        self.s, self.F, self.P = s, F, F.P
        P, u, dev = F.P, s.u, s.dev
        self.stock = torch.as_tensor(u.stock[P.row], device=dev)
        self.sector = torch.as_tensor(s.sector[u.stock[P.row]], device=dev)
        self.y = P.Y.double()
        n = torch.bincount(P.D[P.at], minlength=len(u.d.dates))
        self.v = 1 / n[P.D[P.at]].double() / int((n > 0).sum())                # weights of the validation rows: days alike, stocks of a day alike
        x, e = F.x("fit", "M2", P.at), self.y[P.at] - F.mo["fit"][3]
        self.H, self.q, self.c = x.T @ (x * self.v[:, None]), x.T @ (self.v * e), float((self.v * e**2).sum())
        self.days, self.solved = int((n > 0).sum()), {}

    def coefficients(self, p: str, values) -> torch.Tensor:
        k = (p, *values)
        if k not in self.solved:
            G, b, noise = self.F.sub(p, "M2")
            ridge = torch.as_tensor(values[:-1], dtype=G.dtype, device=G.device)[torch.as_tensor(self.F.L.group, device=G.device)]
            self.solved[k] = fg.by_group(G, b, noise, ridge, values[-1])
        return self.solved[k]

    def global_error(self, values) -> float:
        B = self.coefficients("fit", values)
        return self.c - 2 * float(B @ self.q) + float(B @ (self.H @ B))

    def layers(self, p: str, values, zero: bool):
        """(Global on [1, columns of the corrections], function rows -> these columns, group of each column, their numbers in the set)."""
        B, m = self.coefficients(p, values), self.F.L.n_main
        keep = torch.cat([torch.arange(m, device=B.device), m + torch.nonzero(B[m:])[:, 0]])
        base = 0.0 if zero else float(self.F.mo[p][3])
        phi = lambda at: torch.cat([torch.ones((len(at), 1), dtype=torch.float64, device=at.device), self.F.x(p, "M2", at)[:, keep]], 1)  # noqa: E731
        g = torch.as_tensor(np.concatenate([[self.s.n_group + 1], self.F.L.group, np.full(len(keep) - m, self.s.n_group)]), device=B.device)
        return torch.cat([torch.tensor([base], dtype=B.dtype, device=B.device), B[keep] * (0.0 if zero else 1.0)]), phi, g, keep

    def training(self, p: str, w: torch.Tensor, phi) -> tuple:
        """(A_s, r_s, A_i, r_i) of all sectors and stocks from the ended labels of the part."""
        P, s, dev = self.P, self.s, self.s.dev
        at = torch.as_tensor(np.flatnonzero(P.mask[p]), device=dev)
        weight = torch.as_tensor(P.u.time(P.first[p]) / P.h, device=dev)
        x = phi(at)
        e = self.y[at] - x @ w
        chip = torch.nonzero(torch.as_tensor(P.u.chip[P.row], device=dev)[at])[:, 0]       # a second time, as the sector of Samsung
        unit = torch.cat([self.sector[at], torch.full((len(chip),), s.n_sector - 1, device=dev)])
        q = torch.cat([torch.arange(len(at), device=dev), chip])
        day = P.D[at][q]
        a, b = fg.quasi_demeaned(x[q], e[q], unit, day, s.n_sector)
        A_s, r_s = fg.cross(a, b, weight[day], unit, s.n_sector)
        del a, b
        if p == "refit":                                                                   # Samsung's own ended labels, for its own correction only
            mine = torch.as_tensor(P.own_past["local"], device=dev)
            xm = phi(mine)
            x, e, at = torch.cat([x, xm]), torch.cat([e, self.y[mine] - xm @ w]), torch.cat([at, mine])
        return A_s, r_s, *fg.cross(x, e, weight[P.D[at]], self.stock[at], len(s.sector))

    def state(self, values, zero: bool) -> fg.State:
        w, phi, g, _ = self.layers("fit", values, zero)
        A_s, r_s, A_i, r_i = self.training("fit", w, phi)
        at = self.P.at
        x = phi(at)
        e = self.y[at] - x @ w
        H, q = fg.cross(x, e, self.v, self.stock[at], len(self.s.sector))
        i = torch.unique(self.stock[at])
        return fg.State(A_s, r_s, A_i[i], r_i[i], torch.as_tensor(self.s.sector, device=at.device)[i], H[i], q[i], float((self.v * e**2).sum()), g, self.days)

    def forecast(self, values, zero: bool, ts, ti) -> tuple[dict, dict]:
        w, phi, g, keep = self.layers("refit", values, zero)
        A_s, r_s, A_i, r_i = self.training("refit", w, phi)
        put = lambda t: torch.as_tensor(t, dtype=torch.float64, device=g.device)  # noqa: E731
        sec = fg.posterior(A_s, r_s, put(ts)[g])
        mine = sec[torch.as_tensor(self.s.sector, device=g.device)]
        one = fg.posterior(A_i, r_i - (A_i @ mine[:, :, None])[:, :, 0], put(ti)[g])
        at = torch.as_tensor(dg.test_rows(self.P), device=g.device)
        x, i = phi(at), self.stock[at]
        G = x @ w
        S = (x * mine[i]).sum(1)
        out = {"G": G, "GS": G + S, "GSL": G + S + (x * one[i]).sum(1)}
        name = ["intercept", *(self.F.L.names[j] for j in self.F.L.sets["M2"][keep].tolist())]
        t = self.P.u.d.store.target
        log = {"names": name[1 + self.F.L.n_main :], "table": {"name": name, "Global": w.tolist(), "Samsung_sector": mine[t].tolist(), "Samsung_own": one[t].tolist()}}
        return {k: v.cpu().numpy() for k, v in out.items()}, log


def strengths(s: Setup, now: Pooled, start, zero: bool, years: list) -> tuple[list, list, list, fg.State, dict]:
    """(Global penalties, sector variances, stock variances, state of the window, errors) with the smallest validation error over ``years``:
    [(Pooled, State)], the last one is the window itself with State None."""
    r = s.rule["partial_pooling"]
    ridge, fr, grid = sorted(now.F.l1, reverse=True), list(now.F.fr), sorted(r["variance_over_noise"])
    total = sum(y.days for y, _ in years)
    values, e0 = [start[0]] * s.n_group + [start[1]], None
    if not zero:
        values, e0 = fg.Search(r["rounds"]).run(values, [ridge] * s.n_group + [fr], lambda v: sum(y.days * y.global_error(v) for y, _ in years) / total)
    state = now.state(values, zero)
    states = [q or state for _, q in years]
    n = s.n_group + 2                                                              # main groups, pairs, intercept
    put = lambda t: torch.as_tensor(t, dtype=torch.float64, device=s.dev)  # noqa: E731
    v, e1 = fg.Search(r["rounds"]).run([0.0] * (2 * n), [grid] * (2 * n), lambda v: sum(q.days * q.error(put(v[:n]), put(v[n:])) for q in states) / total)
    return values, v[:n], v[n:], state, {"error_global": e0, "error_without_corrections": sum(q.days * q.c for q in states) / total, "error_all": e1}


# ------------------------------------------------------------------ planted signals


def plant(s: Setup, signal: str, draw: int, size: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """([rows] label, [rows] planted part, [days] KOSPI label) for 5 days; noise as in run_fd.planted, signals as in the diagnosis."""
    u, h = s.u, s.rule["planted"]["horizon"]
    n, j, k, first = len(u.d.dates), u.hs.index(h), len(u.d.store.symbols), u.base["window"]["first_test"]
    rng = np.random.default_rng([draw, 2029])
    sums = lambda e: (np.cumsum(e, 0)[h:] - np.cumsum(e, 0)[:-h]) / np.sqrt(h)  # noqa: E731
    zm, own = sums(rng.standard_normal(n + h)), sums(rng.standard_normal((n + h, k)))[u.day, u.stock]
    ok = (u.member | u.samsung) & np.isfinite(u.z[:, j])
    old = ok & u.member & (u.day < first)
    number = np.random.default_rng([draw, 6])
    b = s.b[:, j] * (number.uniform(0.5, 1.5, k)[u.stock] if signal == "other_beta" else 1.0)
    noise = b * zm[u.day] + own
    x = lambda c: np.nan_to_num(u.x[h][:, u.names.index(c)].astype(float))  # noqa: E731

    def std(v, on=old):
        v = np.clip(v, *np.quantile(v[on], [0.005, 0.995]))
        return (v - v[on].mean()) / v[on].std()

    part, root = np.zeros(len(u.day)), np.sqrt(size / (1 - size)) * noise[old].std()
    if signal in ("weak_market", "other_beta", "unstable_market"):
        g = std(np.nan_to_num(s.day_x[:, s.day_names.index("usd_krw_5")]), np.arange(n) < first)
        if signal == "unstable_market":
            g = g * np.where((np.arange(n) - first) // 250 % 2 == 0, 1.0, -1.0)
        a = root / (b * g[u.day])[old].std()
        part, zm = a * b * g[u.day], zm + a * g
    elif signal != "S0":
        c = number.standard_normal(k)[u.stock]
        minus = np.where((u.stock % 5 == 0) | (u.stock == u.d.store.target), -1.0, 1.0)
        make = {"S1": lambda: x("gap5"), "S2": lambda: x("sens_usd_krw") * x("shock_usd_krw"), "S6a": lambda: std(x("gap5")) * c, "S7": lambda: std(x("gap5")) + std(x("shock_sox")),
                "some_differ": lambda: std(x("ret5")) + std(x("gap5")) * c, "opposite": lambda: std(x("gap5")) * minus}
        part = root * std(make["S2" if signal == "r0_residual" else signal]())
    return np.where(ok, noise + part, np.nan), np.where(ok, part, np.nan), np.where(np.isfinite(s.ym[:, j]), zm, np.nan)


def market_days(s: Setup, k: int, h: int, zm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    start, end = rd.bounds(s.u, k)
    return fg.market_curve(s.day_x, zm, g1.label_masks(len(s.u.d.dates), start, s.u.base["window"]["search"], [h]), 0, np.arange(start, end), s.alphas)


def market_choice(c: np.ndarray, alphas) -> tuple[int, bool]:
    """Way A: smallest error on the validation year; the past mean loses a tie, as in fd.market_ridge."""
    i = int(np.append(c.mean(0)[1:], c.mean(0)[0]).argmin())
    return min(i, len(alphas) - 1), i == len(alphas)


def recovery_rows(s: Setup, at, truth, y, F: dict, head: dict) -> list[dict]:
    rows = []
    for m, f in F.items():
        for who, on in (("99 stocks", s.u.member[at]), ("Samsung", s.u.samsung[at])):
            ok = on & np.isfinite(truth[at]) & np.isfinite(y[at])
            t, v = truth[at][ok], f[ok]
            rows.append(head | {"model": m, "on": who, "miss": ((t - v) ** 2).sum(), "s2": (t**2).sum(), "f2": (v**2).sum(), "y2": (y[at][ok] ** 2).sum()})
    return rows


def table(rows: list[dict]) -> pd.DataFrame:
    g = pd.DataFrame(rows).groupby(["signal", "on", "model"])[["miss", "s2", "f2", "y2"]].sum()
    g["recovery"], g["size"] = np.where(g["s2"] > 0, 1 - g["miss"] / g["s2"].where(g["s2"] > 0), np.nan), g["f2"] / g["y2"]
    return g


def grid_forecast(s: Setup, k: int, h: int, label: np.ndarray, cols=("M2",)) -> tuple[np.ndarray, dict, Fitted, dict]:
    F = Fitted(rd.Problem(s.u, k, h, label, s.dev), s.L)
    out, q = {}, {}
    for name in cols:
        q[name] = F.search(name)
        out[name] = F.forecast(name, q[name]["best"], q[name]["zero"])[0]
    return F.P.row[dg.test_rows(F.P)], out, F, q


def planted_one(s: Setup, clock: dict) -> dict:
    r, rows, h = s.rule["planted"], [], s.rule["planted"]["horizon"]
    j, u = s.u.hs.index(h), s.u
    for signal in ("S0", "S1", "S2", "S6a", "S7", "weak_market", "other_beta", "unstable_market"):
        t = time.perf_counter()
        for draw in r["draws"]:
            y, truth, zm = plant(s, signal, draw, r["rho"])
            residual, m = y - s.b[:, j] * zm[u.day], {}
            for k in (*r["windows"], *r["before"]):
                c, f = market_days(s, k, h, zm)
                i, zero = market_choice(c, s.alphas)
                m[k] = f[:, i] * (0.0 if zero else 1.0)
            for k in r["windows"]:
                at, out, *_ = grid_forecast(s, k, h, y, ("M1", "M2"))
                same, q, *_ = grid_forecast(s, k, h, residual)
                assert np.array_equal(at, same)
                now, lam = rd.bounds(u, k)[0], 0.0
                if k - 1 in m:
                    d = np.arange(rd.bounds(u, k - 1)[0], now - h)
                    lam = fg.shrink((zm * s.um[:, j])[d], m[k - 1][: len(d)] * s.um[d, j])
                market = s.b[at, j] * m[k][u.day[at] - now]
                out |= {"M3": q["M2"], "M4": q["M2"] + lam * market, "market_full": market, "market_shrunk": lam * market}
                rows += recovery_rows(s, at, truth, y, out, {"signal": signal, "size": r["rho"], "draw": draw, "window": k, "lambda": lam})
        clock[signal] = round(time.perf_counter() - t, 1)
        print(signal, clock[signal], "s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "planted_1_windows.csv", index=False)
    g = table(rows)
    g.to_csv(OUT / "planted_1.csv")
    a, e = lambda x, m, c: float(g.loc[(x, "99 stocks", m), c]), r["gates"]  # noqa: E731
    ok = {f"quiet {m}": a("S0", m, "size") <= e["quiet"] for m in ("M1", "M2", "M3", "M4")}
    ok |= {f"{x} {m}": a(x, m, "recovery") >= e[x]["least"] for x in ("S1", "S2") for m in e[x]["models"]}
    print(g[["recovery", "size"]].unstack(2).round(4).to_string())
    return ok


def planted_two(s: Setup, clock: dict) -> dict:
    r, rows, logs = s.rule["planted"], [], {}
    h, u = r["horizon"], s.u
    j = u.hs.index(h)
    for signal, size in (("S0", r["rho"]), *r["larger"].items()):
        t = time.perf_counter()
        for draw in r["draws"]:
            y, truth, zm = plant(s, signal, draw, size)
            for k in r["windows"]:
                at, out, F, q = grid_forecast(s, k, h, y - s.b[:, j] * zm[u.day])
                q, P = q["M2"], Pooled(s, F)
                v, ts, ti, _, _ = strengths(s, P, F.penalty(q["best"]), q["zero"], [(P, None)])
                f, _ = P.forecast(v, q["zero"], ts, ti)
                logs[f"{signal}/{draw}/{k}"] = {"global": v, "sector": ts, "stock": ti, "past_mean": q["zero"]}
                rows += recovery_rows(s, at, truth, y, {"M4 without market": out["M2"], **{f"M5 {a}": b for a, b in f.items()}}, {"signal": signal, "size": size, "draw": draw, "window": k})
        clock[signal] = round(time.perf_counter() - t, 1)
        print(signal, clock[signal], "s", flush=True)
    # M6: first the R0 of every stock on the planted label
    t, cells = time.perf_counter(), [(x, d) for x in ("S0", "r0_residual") for d in r["draws"]]
    made = [plant(s, x, d, r["rho"]) for x, d in cells]
    Y = np.full((len(u.d.store.day), len(cells)), np.nan)
    Y[u.inp.row] = np.column_stack([m[0] for m in made])
    who = SimpleNamespace(d=u.d, base=u.base, rule=s.fd_rule, ret=s.ret)
    r0 = np.nan_to_num(rf.r0_forecasts(who, Y, [h] * len(cells), np.unique(u.stock)))[u.inp.row]
    clock["R0 of planted labels"] = round(time.perf_counter() - t, 1)
    print("R0", clock["R0 of planted labels"], "s", flush=True)
    t = time.perf_counter()
    for i, (x, draw) in enumerate(cells):
        y, truth = made[i][:2]
        e, g = np.where(u.day >= s.oof, y - r0[:, i], np.nan), {}
        for k in (7, 8, 15, 16):
            at, out, *_ = grid_forecast(s, k, h, e)
            g[k] = at, out["M2"]
        for k in (8, 16):
            a, f = g[k - 1]
            ok = u.member[a] & (u.day[a] + h < rd.bounds(u, k)[0])
            lam = fg.shrink((e * s.unit[:, j])[a[ok]], f[ok] * s.unit[a[ok], j])
            at, f = g[k]
            rows += recovery_rows(s, at, truth, y, {"M6 part added to R0": lam * f, "M6": r0[at, i] + lam * f, "M0": r0[at, i]},
                                  {"signal": x if x != "S0" else "S0 with R0", "size": r["rho"], "draw": draw, "window": k, "lambda": lam})
    clock["M6"] = round(time.perf_counter() - t, 1)
    pd.DataFrame(rows).to_csv(OUT / "planted_2_windows.csv", index=False)
    mf.write_json(OUT / "planted_2_strengths.json", logs)
    g = table(rows)
    g.to_csv(OUT / "planted_2.csv")
    a, e = lambda x, m, c: float(g.loc[(x, "99 stocks", m), c]), r["gates"]  # noqa: E731
    print(g[["recovery", "size"]].round(4).to_string())
    return {"quiet M5": a("S0", "M5 GSL", "size") <= e["quiet"], "quiet M6": a("S0 with R0", "M6 part added to R0", "size") <= e["quiet"],
            "r0_residual M6": a("r0_residual", "M6 part added to R0", "recovery") >= e["r0_residual"]["least"],
            "S6a larger, M5 - M4": a("S6a", "M5 GSL", "recovery") - a("S6a", "M4 without market", "recovery") >= e["S6a_larger"]["M5_minus_M4"]}


# ------------------------------------------------------------------ realized returns


def stamp(s: Setup) -> dict:
    return {"written_at": mf.utc_now(), "config": s.rule, "config_sha256": mf.sha256_lf(CONFIG), "code_sha256": {f.as_posix(): mf.sha256_lf(f) for f in CODE},
            "last_day": str(s.u.d.dates[-1].date()), "environment": mf.environment(), **mf.git_info()}


def kept(tag: str, k: int, make) -> tuple[dict, dict]:
    file, js, key = ART / f"{tag}_{k:02d}.npz", ART / f"{tag}_{k:02d}.json", mf.sha256_lf(CONFIG)
    if not js.exists():
        t = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        a, log = make()
        np.savez_compressed(file, **a)
        gib = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        js.write_text(json.dumps({"config": key, "log": log, "seconds": time.perf_counter() - t, "gpu_gib": gib}), encoding="utf-8")
        print(tag, k, round(time.perf_counter() - t), "s", round(gib, 1), "GiB", flush=True)
    j = json.loads(js.read_text(encoding="utf-8"))
    if j["config"] != key:
        raise SystemExit(f"{js} belongs to other rules")
    q = np.load(file)
    return {n: q[n] for n in q.files}, j["log"]


def grid_model(s: Setup, k: int, label: np.ndarray, todo: dict[str, str], before: list[dict]) -> tuple[dict, dict]:
    """Models with the 48 penalties: ``todo`` {name: set of columns}; both ways to choose. ``before``: the files of windows 1 .. k-1."""
    out, log = {}, {}
    for j, h in enumerate(s.u.hs):
        F = Fitted(rd.Problem(s.u, k, h, label[:, j], s.dev), s.L)
        out["at"] = F.P.row[dg.test_rows(F.P)]
        order = fg.strength_order(len(F.l1), len(F.fr))
        for name, cols in todo.items():
            q = F.search(cols)
            years = [b[f"curve/{name}/{h}"] for b in before] + [q["curve"]] if k else []
            for w, (i, zero) in {"A": (q["best"], q["zero"]), "B": fg.steady(years, h, order)}.items():
                out[f"{name}/{w}/{h}"], log[f"{name}/{w}/{h}"] = F.forecast(cols, i, zero)
            out[f"curve/{name}/{h}"] = q["curve"]
        log[f"loss/{h}"] = F.P.log
    return out, log


def market_model(s: Setup, k: int, before: list[dict]) -> tuple[dict, dict]:
    out, log = {}, {}
    for j, h in enumerate(s.u.hs):
        c, f = market_days(s, k, h, s.zm[:, j])
        years = [b[f"curve/{h}"] for b in before] + [c] if k else []
        for w, (i, zero) in {"A": market_choice(c, s.alphas), "B": fg.steady(years, h, np.arange(len(s.alphas))[::-1])}.items():
            out[f"{w}/{h}"], log[f"{w}/{h}"] = f[:, i] * (0.0 if zero else 1.0), {"alpha": s.alphas[i], "past_mean": zero}
        out[f"curve/{h}"] = c
    return out, log


def run_grid(s: Setup, tag: str, label: np.ndarray, todo: dict[str, str]) -> list[tuple[dict, dict]]:
    got = []
    for k in WINDOWS:                                                                   # the validation year of window 1 is the first completed one
        got.append(kept(tag, k, lambda: grid_model(s, k, label, todo, [g[0] for g in got[1:]])))  # noqa: B023
    return got


def run_market(s: Setup) -> list[tuple[dict, dict]]:
    got = []
    for k in WINDOWS:
        got.append(kept("market", k, lambda: market_model(s, k, [g[0] for g in got[1:]])))  # noqa: B023
    return got


def run_pooled(s: Setup, m3: list[tuple[dict, dict]]) -> list[tuple[dict, dict]]:
    """M5. The years of way B are held in memory, so all windows are made in one run."""
    got, years = [], {h: [] for h in s.u.hs}

    def make(k):
        out, log = {}, {}
        for j, h in enumerate(s.u.hs):
            P, state = Pooled(s, Fitted(rd.Problem(s.u, k, h, s.zu[:, j], s.dev), s.L)), None
            out["at"] = P.P.row[dg.test_rows(P.P)]
            for w in WAYS:
                c = m3[k][1][f"M3/{w}/{h}"]
                start, zero = (c["ridge"], c["fraction"]), c["past_mean"]
                if w == "B" and k == 0:
                    v, ts, ti, info = [start[0]] * s.n_group + [start[1]], [0.0] * (s.n_group + 2), [0.0] * (s.n_group + 2), {}
                else:
                    v, ts, ti, state, info = strengths(s, P, start, zero, [*(years[h] if w == "B" else []), (P, None)])
                f, more = P.forecast(v, zero, ts, ti)
                out |= {f"M5_{a}/{w}/{h}": b for a, b in f.items()}
                log[f"M5/{w}/{h}"] = {"ridge": v[:-1], "fraction": v[-1], "past_mean": zero, "sector_variance": ts, "stock_variance": ti, "pairs": more["names"], "table": more["table"], **info}
            if k:                                                                       # only the cross products are needed later
                P.F.z, P.F.mo["refit"], P.F.P = {}, None, None
                P.P = P.v = P.y = P.stock = P.sector = None
                P.solved = {q: a for q, a in P.solved.items() if q[0] == "fit"}
                years[h].append((P, state))
        return out, log

    done = [(ART / f"pooled_{k:02d}.json").exists() for k in WINDOWS]
    if any(done) and not all(done):
        raise SystemExit("M5 was interrupted: delete artifacts/pooled_* and start again")
    for k in WINDOWS:
        got.append(kept("pooled", k, lambda: make(k)))  # noqa: B023
    return got


# ------------------------------------------------------------------ putting the parts together


def together(s: Setup, one, m3, market, pooled=None, resid=None) -> tuple[np.ndarray, dict, list[dict]]:
    """(rows, {model/way/h: forecast in units, past mean = 0}, lambdas). Lambdas from earlier windows whose labels have ended, in log returns."""
    u, F, lam = s.u, {}, []
    at = np.concatenate([g[0]["at"] for g in one])
    for q in (m3, pooled, resid):
        assert q is None or np.array_equal(np.concatenate([g[0]["at"] for g in q]), at)
    d0, step, day = u.base["window"]["first_test"], u.base["window"]["step"], u.day[at]
    win = (day - d0) // step
    for j, h in enumerate(u.hs):
        unit, e = s.unit[at, j], s.y[at, j] - s.r0[at, j]
        r0 = (s.r0[at, j] - s.mean[at, j]) / unit
        m, um = (s.ym - s.mm)[d0:, j], s.um[d0:, j]
        for a in WAYS:
            cat = lambda q, n: np.concatenate([g[0][f"{n}/{a}/{h}"] for g in q]).astype(float)  # noqa: E731, B023
            F |= {f"{n}/{a}/{h}": cat(one, n) for n in ("M1", "M2")} | {f"M0/{a}/{h}": r0}
            m3f, fm, res = cat(m3, "M3"), np.concatenate([g[0][f"{a}/{h}"] for g in market]), cat(resid, "M6") if resid else None
            lm, lg = np.zeros(len(WINDOWS)), np.zeros(len(WINDOWS))
            for k in WINDOWS:
                now = d0 + k * step
                old = np.arange(max(now - h - d0, 0))                                    # days whose label ended before the window
                lm[k] = fg.shrink(m[old], (fm * um)[old])
                if resid:
                    ok = u.member[at] & (day + h < now)
                    lg[k] = fg.shrink(e[ok], (unit * res)[ok])
                lam.append({"way": a, "h": h, "window": k, "lambda_m": lm[k], "lambda_g": lg[k] if resid else np.nan})
            full = s.b[at, j] * fm[day - d0]
            F |= {f"M3/{a}/{h}": m3f, f"market_full/{a}/{h}": full, f"market_shrunk/{a}/{h}": lm[win] * full, f"M4/{a}/{h}": m3f + lm[win] * full, f"M4_full/{a}/{h}": m3f + full}
            if pooled:
                F |= {f"M5_{q}/{a}/{h}": lm[win] * full + cat(pooled, f"M5_{q}") for q in ("G", "GS")}
                F |= {f"M5/{a}/{h}": lm[win] * full + cat(pooled, "M5_GSL"), f"M5_stock_part/{a}/{h}": cat(pooled, "M5_GSL")}
            if resid:
                F |= {f"M6/{a}/{h}": r0 + lg[win] * res, f"M6_full/{a}/{h}": r0 + res, f"M6_part/{a}/{h}": lg[win] * res}
    return at, F, lam


def held() -> bool:
    """The rule of the config: the market decomposition got worse -> no M5."""
    return json.loads((OUT / "stage_1.json").read_text(encoding="utf-8"))["hold_M5"]


def load(s: Setup, two: bool):
    one, m3, mk = run_grid(s, "one", s.u.z, {"M1": "M1", "M2": "M2"}), run_grid(s, "m3", s.zu, {"M3": "M2"}), run_market(s)
    more = [None if held() else run_pooled(s, m3), run_grid(s, "resid", s.ze, {"M6": "M2"})] if two else []
    return together(s, one, m3, mk, *more), (one, m3, mk, *more)


def stock_error(s: Setup, at, f, j) -> float:
    ok = s.u.member[at] & np.isfinite(s.u.z[at, j])
    return float(pd.Series((s.u.z[at, j] - f)[ok] ** 2).groupby(s.u.day[at][ok]).mean().mean())


# ------------------------------------------------------------------ checks on the real rows


def check(s: Setup) -> dict:
    u, rep = s.u, {}
    held_rows = u.member | u.samsung
    old = np.load("experiments/fd_full/artifacts/final.npz")
    place, saved_k = np.flatnonzero(held_rows)[old["at"]], []
    rep["R0 in units, largest difference from fd_full"] = float(np.nanmax(np.abs((s.r0 - s.mean)[place] / s.unit[place] - old["R0"])))
    same, gap = 0, 0.0
    for k in WINDOWS:
        a, b = rd.bounds(u, k)
        same += np.array_equal(np.sort(np.load(dg.ART / f"real_{k:02d}.npz")["at"]), np.flatnonzero(held_rows & (u.day >= a) & (u.day < b)))
        q, f = np.load(f"experiments/fd_full/artifacts/window_{k:02d}.npz"), market_model(s, k, [])[0]
        d = u.day[np.flatnonzero(held_rows)[q["at"]]] - a
        gap = max(gap, max(float(np.abs(f[f"A/{h}"][d] - q["kospi"][:, j]).max()) for j, h in enumerate(u.hs)))
        saved_k.append(q["kospi"])
    rep["windows whose rows equal the saved ones"] = int(same)
    rep["KOSPI forecast, largest difference from fd_full"] = gap
    rep["Beta x KOSPI forecast, largest difference from fd_full"] = float(np.abs(s.b[place] * np.concatenate(saved_k) - old["KOSPI_only"]).max())
    part = fd.split(s.y, s.mean, s.beta, s.ym[u.day], s.mm[u.day]) / s.unit
    back = s.mean + s.beta[:, None] * (s.ym - s.mm)[u.day] + s.unit * part
    rep["return from its parts, largest difference"] = float(np.nanmax(np.abs(back - s.y)))
    rep["labels that end after 2024-12-18"] = int(sum(np.isfinite(u.z[u.day + h >= len(u.d.dates), j]).sum() for j, h in enumerate(u.hs)))
    # later days changed: Beta, past means and sd of the days before stay
    t0, st, ret, kospi, t = 5000, u.d.store, s.ret.copy(), s.kospi.copy(), u.base["targets"]["own"]
    ret[st.day > t0] *= -3
    kospi[t0 + 1 :] *= -2
    beta = past_beta(ret, kospi[st.day], st.start, s.fd_rule["parts"]["beta"])[u.inp.row]
    _, mm, um = kospi_parts(kospi, u.hs, t["vol_days"], t["vol_floor"])
    rep["Beta of earlier days after changing later days"] = float(np.abs(beta - s.beta)[u.day <= t0].max())
    rep["KOSPI mean and sd of earlier days after changing later days"] = float(max(np.nanmax(np.abs(a - b)[: t0 + 1]) for a, b in ((mm, s.mm), (um, s.um))))
    # window 8, 5 days, M3 and M5 with fixed strengths: later rows, labels that end later, same-day inputs of the other stocks
    k, start, keep, n = 8, rd.bounds(u, 8)[0], u.x[5], s.n_group

    def go(x, label):
        u.x[5] = x
        try:
            P = Pooled(s, Fitted(rd.Problem(u, k, 5, label, s.dev), s.L))
            return P.P.row[dg.test_rows(P.P)], P.F.forecast("M2", 20, False)[0], P.forecast([1.0] * n + [0.45], False, [0.001] * (n + 2), [0.003] * (n + 2))[0]["GSL"]
        finally:
            u.x[5] = keep

    far = lambda a, b, on: float(max(np.abs(a[1] - b[1])[on].max(), np.abs(a[2] - b[2])[on].max()))  # noqa: E731
    first = go(keep, s.zu[:, 1])
    day, every = u.day[first[0]], np.ones(len(first[0]), bool)
    rep["same run twice"] = far(first, go(keep, s.zu[:, 1]), every)
    x, y = keep.copy(), s.zu[:, 1].copy()
    x[u.day > start + 100] *= -4
    y[(u.day + 5 >= start) & np.isfinite(y)] = 4.0
    rep["forecast after changing later rows and labels that end later"] = far(first, go(x, y), day <= start + 100)
    x = keep.copy()
    x[(u.day >= start) & ~u.samsung] = np.nan
    rep["Samsung's forecast without the same-day inputs of the others"] = far(first, go(x, s.zu[:, 1]), u.samsung[first[0]])
    F = Fitted(rd.Problem(u, k, 5, s.zu[:, 1], s.dev), s.L)
    w = Pooled(s, F).forecast([3.0] * n + [0.6], False, [0.0] * (n + 2), [0.0] * (n + 2))[0]["GSL"]
    rep["M5 without corrections and with equal penalties against the stock part of M4"] = float(np.abs(w - F.forecast("M2", 5 * 6 + 2, False)[0]).max())
    F = Fitted(rd.Problem(u, 16, 1, u.z[:, 0], s.dev), s.L)
    q = F.search("M1")
    rep["M1 window 16, 1 day, largest difference from the saved only_stock_columns"] = float(np.abs(F.forecast("M1", q["best"], q["zero"])[0] - np.load(dg.ART / "real_16.npz")["only_stock_columns/1"]).max())
    return rep


def main(argv: list[str] | None = None) -> int:
    from src.tchin.models.baselines.deep import resolve_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for q in ("check", "time", "one"):
        ap.add_argument(f"--{q}", action="store_true")
    ap.add_argument("--planted", type=int, choices=(1, 2))
    ap.add_argument("--real", type=int, choices=(1, 2))
    a = ap.parse_args(argv)
    ART.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    s = Setup(resolve_device())
    print("set up", round(time.perf_counter() - t0), "s", flush=True)
    if a.check:
        rep = check(s)
        mf.write_json(OUT / "check.json", rep | {"written_at": mf.utc_now()})
        print(json.dumps(rep, indent=1))
    if a.time:                                                                         # random labels: no result is seen
        noise = np.where(np.isfinite(s.zu), np.random.default_rng(99).standard_normal(s.zu.shape), np.nan)
        print("seconds: problem and cross products, 48 penalties and forecast, M5; Global solutions, GiB")
        for k in (0, 16):
            for j, h in enumerate(s.u.hs):
                t = [time.perf_counter()]
                F = Fitted(rd.Problem(s.u, k, h, noise[:, j], s.dev), s.L)
                t.append(time.perf_counter())
                q = F.search("M2")
                F.forecast("M2", q["best"], q["zero"])
                t.append(time.perf_counter())
                P = Pooled(s, F)
                v, ts, ti, *_ = strengths(s, P, F.penalty(q["best"]), False, [(P, None)])
                P.forecast(v, False, ts, ti)
                t.append(time.perf_counter())
                print(k, h, np.diff(t).round(1), len(P.solved), round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else "", v, flush=True)
    if a.one:
        run_grid(s, "one", s.u.z, {"M1": "M1", "M2": "M2"})
    if a.planted:
        t, clock = time.perf_counter(), {}
        ok = {k: bool(v) for k, v in (planted_one if a.planted == 1 else planted_two)(s, clock).items()}
        mf.write_json(OUT / f"planted_{a.planted}.json", {"gates": ok, "passed": all(ok.values()), "seconds": time.perf_counter() - t, "clock": clock, **stamp(s)})
        print(ok)
    if a.real:
        js = OUT / f"planted_{a.real}.json"
        g = json.loads(js.read_text(encoding="utf-8")) if js.exists() else {}
        if not g.get("passed") or g.get("config_sha256") != mf.sha256_lf(CONFIG):
            print("the planted test has not passed with these rules; realized returns are not used")
            return 1
        (at, F, lam), _ = load(s, a.real == 2)
        if a.real == 1:
            err = {m: [stock_error(s, at, F[f"{m}/A/{h}"], j) for j, h in enumerate(s.u.hs)] for m in ("M1", "M2", "M3", "M4")}
            worse = int(sum(x > y for x, y in zip(err["M4"], err["M2"], strict=True)))
            mf.write_json(OUT / "stage_1.json", {"error": err, "M4_above_M2_at": worse, "hold_M5": worse >= 2, **stamp(s)})
            print(err, "hold M5:", worse >= 2)
        np.savez_compressed(ART / f"final_{a.real}.npz", at=at, **{k: v.astype(np.float32) for k, v in F.items()})
        pd.DataFrame(lam).to_csv(OUT / f"lambda_{a.real}.csv", index=False)
        mf.write_json(OUT / f"manifest_{a.real}.json", stamp(s))
    print("all", round(time.perf_counter() - t0), "s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
