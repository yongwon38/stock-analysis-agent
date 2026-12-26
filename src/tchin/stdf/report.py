"""Scores of saved STDF-Net forecasts: accuracy, distributions, money, ledger, resources (STDF-SPEC §8.2, §11, §12.4)."""
from __future__ import annotations

import ctypes
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from src.tchin.evaluation import calibration as cal
from src.tchin.evaluation import portfolio as pf
from src.tchin.evaluation.bootstrap import block_bootstrap_ci, hac_mean_test
from src.tchin.hr import band
from src.tchin.ra.evaluate import clark_west
from src.tchin.stdf import models as M
from src.tchin.stdf.data import Data

BLOCKS = (5, 20, 60, 250)
SHOWN = ("R0", "SUM", "L0", "K-dlm", "F0", "F1", "U0")


def score(d: Data, y, mu, lvl, r0, h: int) -> dict:
    """Accuracy against the historical mean and against R0 on the same origins."""
    # REQ: STDF-SPEC-§11.1, SPEC-§8.1-06~10
    at = d.first_test + np.flatnonzero(np.isfinite(y[d.first_test:]) & np.isfinite(mu[d.first_test:]))
    y, mu, m, r, late = y[at], mu[at], lvl[at], r0[at], np.asarray(d.dates[at] >= pd.Timestamp(d.cfg["split"]))
    e, e0, er, main = (y - mu) ** 2, (y - m) ** 2, (y - r) ** 2, max(20, h)
    up, down, dm = mu > 0, mu < 0, mu - m
    moves = dm.std() > 1e-12
    out = {"n": len(at), "r2": 1 - e.sum() / e0.sum(), "r2_inc_r0": 1 - e.sum() / er.sum(), "rmse": e.mean() ** 0.5, "mae": np.abs(y - mu).mean(),
           "r2_before_split": 1 - e[~late].sum() / e0[~late].sum(), "r2_after_split": 1 - e[late].sum() / e0[late].sum(),
           "up_calls": int(up.sum()), "up_precision": (y[up] > 0).mean() if up.any() else np.nan, "up_recall": (up & (y > 0)).sum() / (y > 0).sum(),
           "down_calls": int(down.sum()), "down_precision": (y[down] < 0).mean() if down.any() else np.nan,
           "down_recall": (down & (y < 0)).sum() / (y < 0).sum(), "share_up": (y > 0).mean(), "share_down": (y < 0).mean(),
           "slope": dm @ (y - m) / (dm @ dm) if moves else np.nan, "at_mean": float((np.abs(dm) < 1e-12).mean()),
           "corr_r0": np.corrcoef(dm, r - m)[0, 1] if moves and (r - m).std() > 1e-12 else np.nan}
    blocks = (at - d.first_test) // 250
    out["windows_better_than_r0"] = int(sum(e[blocks == k].sum() < er[blocks == k].sum() - 1e-15 for k in np.unique(blocks)))
    for k, base in (("r2", e0), ("r2_inc", er)):
        diff = e - base
        if np.allclose(diff, 0, atol=1e-18):
            continue
        ci = {q: [-x / base.mean() for x in block_bootstrap_ci(diff, q)][::-1] for q in sorted({*BLOCKS, main})}
        out |= {f"{k}_lo": ci[main][0], f"{k}_hi": ci[main][1], f"{k}_p_hac": hac_mean_test(diff, h=h)["p_value"],
                f"{k}_blocks": "; ".join(f"{q}: [{a:.4f}, {z:.4f}]" for q, (a, z) in ci.items())}
    if h > 2:
        out["r2_non_overlapping"] = 1 - e[::h].sum() / e0[::h].sum()
    return out | {"cw_p_vs_mean": clark_west(y, m, mu, h)}


def pairs(b) -> pd.DataFrame:
    """R2 of A relative to B on the same origins, with 20-day blocks: the comparisons of the ablation matrix."""
    # REQ: STDF-SPEC-§10 (L1/L0, K1/K0, F0/direct, F1/F0, S2 on the same dates)
    d, rows, s = b.d, [], slice(b.d.first_test, None)
    for t, todo in d.cfg["pairs"].items():
        for p, q in todo:
            e, f = ((d.y[t] - b.mu[t, k])[s] ** 2 for k in (p, q))
            ok = np.isfinite(e) & np.isfinite(f)
            diff, base = (e - f)[ok], f[ok].mean()
            lo, hi = block_bootstrap_ci(diff, 20)
            rows.append({"target": t, "model": p, "against": q, "n": int(ok.sum()), "r2_inc": -diff.mean() / base, "lo": -hi / base, "hi": -lo / base})
    return pd.DataFrame(rows)


def slopes(d: Data, mu: np.ndarray) -> list[dict]:
    """D1: realized return of each session per point of the close-to-close forecast."""
    # REQ: STDF-SPEC-§10 D1
    rows, k = [], 20
    for t in d.cfg["targets"]:
        for name, first in (("all", d.dates[d.first_test]), ("after_split", pd.Timestamp(d.cfg["split"]))):
            at = np.flatnonzero(np.isfinite(mu) & np.isfinite(d.y[t]) & np.asarray(d.dates >= first))
            x, y, n = mu[at], d.y[t][at], len(at)
            rng = np.random.default_rng(0)
            i = ((rng.integers(0, n, (2000, -(-n // k)))[:, :, None] + np.arange(k)) % n).reshape(2000, -1)[:, :n]
            bx, by = x[i], y[i]
            bx = bx - bx.mean(1, keepdims=True)
            bs = (bx * by).sum(1) / (bx ** 2).sum(1)
            x0 = x - x.mean()
            rows.append({"target": t, "period": name, "n": n, "slope": x0 @ y / (x0 @ x0), "lo": np.quantile(bs, 0.025), "hi": np.quantile(bs, 0.975)})
    return rows


# ------------------------------------------------------------------ distributions


def dist_row(y, dist: cal.Dist, **label) -> dict:
    q = lambda p: dist.loc + dist.scale * (stats.norm.ppf(p) if dist.df is None else stats.t.ppf(p, dist.df))  # noqa: E731
    return {**label, "n": len(y), "nll": cal.nll(y, dist), "crps": cal.crps(y, dist),
            **{f"cover_{k}": v for k, v in cal.coverage(y, dist, (0.5, 0.8, 0.9, 0.95)).items()}, "width_80": float(np.mean(q(0.9) - q(0.1))),
            "pit_ks": float(stats.kstest(cal.pit(y, dist), "uniform").statistic), "var1_breach": float(np.mean(y < q(0.01))),
            "var5_breach": float(np.mean(y < q(0.05)))}


def sample_scores(y: np.ndarray, xs: list[np.ndarray]) -> dict:
    """Scores of sorted samples; the density is not defined for them, so there is no NLL."""
    crps, u, q = [], [], []
    for v, x in zip(y, xs, strict=True):
        n = len(x)
        crps.append(np.abs(x - v).mean() - (2 * np.arange(1, n + 1) - n - 1) @ x / n ** 2)
        u.append((x < v).mean())
        q.append(np.quantile(x, [0.01, 0.05, 0.1, 0.9]))
    u, q = np.array(u), np.array(q)
    return {"n": len(y), "crps": float(np.mean(crps)), **{f"cover_{c}": float(np.mean(np.abs(u - 0.5) <= c / 2)) for c in (0.5, 0.8, 0.9, 0.95)},
            "width_80": float(np.mean(q[:, 3] - q[:, 2])), "pit_ks": float(stats.kstest(u, "uniform").statistic),
            "var1_breach": float(np.mean(y < q[:, 0])), "var5_breach": float(np.mean(y < q[:, 1]))}


def distributions(b, paths: dict, keep: dict) -> pd.DataFrame:
    """Each mean with the GARCH-t scale; the DLM's own variance; N + D under joint, covariance and independent residuals."""
    # REQ: STDF-SPEC-§7.3, STDF-SPEC-§8.2
    d, rows, late = b.d, [], np.arange(b.d.n) >= b.d.first_test
    for t in d.cfg["targets"]:
        y, (var, nu, _) = d.y[t], paths[t]
        sc = np.sqrt(var * (nu - 2) / nu)
        ok = np.isfinite(y) & late & np.isfinite(sc)
        for m, mu in {"mean": b.lvl[t], **{m: b.mu[t, m] for m in SHOWN if (t, m) in b.mu}}.items():
            rows.append(dist_row(y[ok], cal.Dist("t", mu[ok], sc[ok], nu[ok]), target=t, mean=m, spread="garch-t"))
        f, st = b.st[t, "K-dlm"]
        i = np.arange(d.first_block, d.n)
        c = np.repeat(st.choice[0], 250)[: len(i)]
        sv = np.full(d.n, np.nan)
        sv[i] = np.where(c >= 0, f.extra["state_var"][np.maximum(c, 0), i], np.nan)
        r = pd.Series((y - b.mu[t, "K-dlm"]) ** 2).shift(b.h[t]).expanding(250).mean().to_numpy()
        ok = np.isfinite(y) & late & np.isfinite(sv + r)
        rows.append(dist_row(y[ok], cal.Dist("normal", b.mu[t, "K-dlm"][ok], np.sqrt(sv + r)[ok], None), target=t, mean="K-dlm",
                             spread="state + constant noise, normal") | {"state_share_of_variance": float(np.mean(sv[ok] / (sv + r)[ok]))})
    return pd.DataFrame(rows + session_sum(b, paths) + factor_distribution(b, keep["F0"], paths))


def session_sum(b, paths: dict) -> list[dict]:
    d, y, (vn, _, _), (vd, _, _), (_, nu, _) = b.d, b.d.y["CC"], paths["N"], paths["D"], paths["CC"]
    mn, md = b.mu["N", "R0"], b.mu["D", "R0"]
    zn, zd = (d.y["N"] - mn) / np.sqrt(vn), (d.y["D"] - md) / np.sqrt(vd)
    rng, got, corr = np.random.default_rng(d.cfg["seed"]), {"joint": [], "independent": []}, []
    at = [t for t in range(d.first_test, d.n) if np.isfinite(y[t]) and np.isfinite(d.y["N"][t])]
    loc, sc = [], []
    for t in at:
        past = np.arange(max(d.first_block, t - 1000), t)  # both labels of origin t - 1 are known at the close of t
        past = past[np.isfinite(zn[past]) & np.isfinite(zd[past])]
        a, c, mu, sn, sd = zn[past], zd[past], mn[t] + md[t], np.sqrt(vn[t]), np.sqrt(vd[t])
        corr.append(0.9 * np.corrcoef(a, c)[0, 1])  # shrunk toward zero; below one in size, so the matrix is PSD
        loc.append(mu)
        sc.append(np.sqrt((vn[t] + vd[t] + 2 * corr[-1] * sn * sd) * (nu[t] - 2) / nu[t]))
        got["joint"].append(np.sort(mu + sn * a + sd * c))
        got["independent"].append(np.sort(mu + sn * a + sd * rng.permutation(c)))
    rows = [dist_row(y[at], cal.Dist("t", np.array(loc), np.array(sc), nu[at]), target="CC", mean="SUM", spread="N and D scales with covariance, t")
            | {"nd_correlation": float(np.mean(corr))}]
    return rows + [{"target": "CC", "mean": "SUM", "spread": f"N and D past residuals, {k}", **sample_scores(y[at], got[k])} for k in got]


def factor_distribution(b, r: dict, paths: dict) -> list[dict]:
    """beta' Cov(f - f_hat) beta + var(residual) + exposure error, from the last 250 known days."""
    # REQ: STDF-SPEC-§8.2 (factor covariance, residual variance, exposure uncertainty)
    d, y, (_, nu, _), w = b.d, b.d.y["CC"], paths["CC"], r["which"][0]
    err = pd.DataFrame((r["f"] - r["common"]["mean"])[w].T).shift(1)
    cov = np.stack([err[i].rolling(250, min_periods=100).cov(err[j]).to_numpy() for i in (0, 1) for j in (0, 1)], -1).reshape(-1, 2, 2)
    beta = r["beta"][0]
    a = pd.Series(y - np.einsum("tk,kt->t", beta, r["f"][w])).shift(1).rolling(250, min_periods=100).var().to_numpy()
    v = np.einsum("ti,tij,tj->t", beta, cov, beta) + a + np.einsum("tij,tji->t", cov, r["inv"][0]) * a
    ok = np.isfinite(y) & np.isfinite(v) & (np.arange(d.n) >= d.first_test)
    return [dist_row(y[ok], cal.Dist("t", b.mu["CC", "F0"][ok], np.sqrt(v * (nu - 2) / nu)[ok], nu[ok]), target="CC", mean="F0",
                     spread="factor + residual, last 250 days, t")]


# ------------------------------------------------------------------ money


def fill_some(pos: np.ndarray, missed: np.ndarray) -> np.ndarray:
    """An unfilled order leaves the position as it was; it is sent again the next day if it is still wanted."""
    out, now = pos.copy(), 0.0
    for i in range(len(pos)):
        now = now if missed[i] else pos[i]
        out[i] = now
    return out


def day_trades(mu: np.ndarray, ret: np.ndarray, limit: float, cost: float, missed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Buy at the open when the forecast is above ``limit``, sell at that close. Net simple returns and positions."""
    pos = (np.nan_to_num(mu) > limit) & np.isfinite(ret) & ~missed
    return np.where(pos, (1 + np.nan_to_num(np.expm1(ret))) * (1 - cost) / (1 + cost) - 1, 0.0), pos


def money(b, names: list | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The fixed +-0.30% rule filled at the next open; and buy at the open, sell at the close for the session forecasts."""
    # REQ: STDF-SPEC-§11.2, STDF-SPEC-§2.3 (slippage and unfilled orders), SPEC-§8.1-11~13
    d, c, s = b.d, b.d.cfg["economics"], slice(b.d.first_test, None)
    px, day = d.px.iloc[s], d.dates[s]
    m, n, rows, curves = band.market(px), len(px), [], {}
    names = names or [("CC", k) for k in ("R0", "SUM", "L0", "K-dlm", "direct", "F0", "F1", "U0", "T0-auto")] + [("OO", k) for k in ("R0", "P", "L0", "K-dlm", "F0", "F1")]
    lost, none = np.random.default_rng(d.cfg["seed"]).random(n) < c["unfilled"], np.zeros(n, bool)
    cases = [(q, 0.0, none) for q in c["costs_per_side"]] + [(0.0015, c["slippage"], none), (0.0015, 0.0, lost)]
    for cost, extra, missed in cases:
        case = {"cost": cost, "slippage": extra, "unfilled": float(missed.mean())}
        hold = band.run(m, np.ones(n), cost + extra)
        part = [{"model": "hold", "target": "", "trades": 1, **pf.summarize(hold, hold["equity"], 1)}]
        for t, k in names:
            pos = fill_some(pf.positions(b.mu[t, k][s], c["band"]), missed)
            sim = band.run(m, pos, cost + extra)
            ex = np.diff(np.log(sim["equity"])) - np.diff(np.log(hold["equity"]))
            lo, hi = block_bootstrap_ci(ex, 20)
            part.append({"model": k, "target": t, "trades": int(np.abs(np.diff(pos, prepend=0.0)).sum()), "excess": ex.mean() * 252,
                         "excess_lo": lo * 252, "excess_hi": hi * 252, **pf.summarize(sim, hold["equity"], 1)})
            if cost == 0.0015 and not extra and not missed.any():
                curves |= {f"{t} {k}": sim["equity"], "hold": hold["equity"]}
        pf.add_luck_and_verdict(part)
        rows += [{"rule": "hold between signals", **case, **q} for q in part]
        for k in ("R0", "P", "P-wide") if ("D", "R0") in b.mu else ():
            net, pos = day_trades(b.mu["D", k][s], d.y["D"][s], c["band"], cost + extra, missed)
            eq = np.concatenate([[1.0], np.cumprod(1 + net)])
            lo, hi = block_bootstrap_ci(net, 20)
            rows.append({"rule": "open to close, against cash", **case, "model": k, "target": "D", "trades": int(2 * pos.sum()),
                         "final_krw": pf.START_CAPITAL * eq[-1], "excess": net.mean() * 252, "excess_lo": lo * 252, "excess_hi": hi * 252,
                         "max_drawdown": float((eq / np.maximum.accumulate(eq) - 1).min()), "exposure": float(pos.mean())})
    return pd.DataFrame(rows), pf.START_CAPITAL * pd.DataFrame(curves, index=day)


# ------------------------------------------------------------------ ledger and resources


def ledger(b, keep: dict) -> tuple[pd.DataFrame, float]:
    """Served Samsung forecast = (1 - lambda) level + lambda (market + semiconductor + residual); and the largest gap."""
    # REQ: SPEC-§9-09 (terms add up to the forecast), STDF-SPEC-§12.1
    d, gap, rows = b.d, 0.0, []
    for name in ("F0", "F1"):
        r, (f, st) = keep[name], b.st["CC", name]
        for k, v in enumerate(d.starts):
            t, i = slice(v, min(v + 250, d.n)), st.choice[0, k]
            if v < d.first_test or i < 0:
                continue
            lam, g = st.lam[0, k], r["common"][f.settings[i].design][r["which"][0]][:, t]
            q = pd.DataFrame({"model": name, "date": d.dates[t], "level": (1 - lam) * b.lvl["CC"][t], "market": lam * r["beta"][0, t, 0] * g[0],
                              "semiconductor": lam * r["beta"][0, t, 1] * g[1], "residual": lam * r["resid"][i, 0, t].astype(float),
                              "served": st.served[0, t]})
            gap = max(gap, float((q["level"] + q["market"] + q["semiconductor"] + q["residual"] - q["served"]).abs().max()))
            rows.append(q)
    s = slice(d.first_test, None)
    rows.append(pd.DataFrame({"model": "SUM", "date": d.dates[s], "overnight": b.mu["N", "R0"][s], "intraday": b.mu["D", "R0"][s],
                              "served": b.mu["CC", "SUM"][s]}))
    return pd.concat(rows, ignore_index=True), gap


def peak_memory_mb() -> float:
    if sys.platform != "win32":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong), *((f"s{i}", ctypes.c_size_t) for i in range(8))]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    get = ctypes.windll.psapi.GetProcessMemoryInfo
    get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    get(ctypes.c_void_p(-1), ctypes.byref(c), c.cb)  # -1: this process
    return c.s0 / 2 ** 20                            # the first size is the peak working set


def resources(d: Data) -> dict:
    """Memory, the time of one new day (milliseconds) and the share of origins with a missing input."""
    # REQ: STDF-SPEC-§12.4
    rng, out, s = np.random.default_rng(0), {}, slice(d.first_test, None)

    def timed(f) -> dict:
        t = []
        for _ in range(2000):
            a = time.perf_counter()
            f()
            t.append(time.perf_counter() - a)
        return dict(zip(("p50", "p95", "p99"), (np.percentile(t, [50, 95, 99]) * 1e3).tolist(), strict=True))

    for name, p in (("forecast, 15 inputs", 15), ("forecast, 145 inputs", 145)):
        z, w = rng.standard_normal((2, p))
        out[name] = timed(lambda z=z, w=w: float(z @ w))
    z, eye = rng.standard_normal(15), np.eye(15)
    out["filter update"] = timed(lambda: M.kalman_step(np.zeros(15), eye, z, 0.1, 1.0, 1e-4 * eye, 1.0))
    return {"latency_ms": out, "peak_memory_mb": peak_memory_mb(), "gpu": "not used",
            "origins_with_a_missing_input": float(np.isnan(d.x["preopen"][s]).any(1).mean()),
            "origins_without_open": float(d.px["open"].iloc[s].isna().mean())}
