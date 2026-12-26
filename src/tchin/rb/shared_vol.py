"""The shared 50-stock hierarchy learned on volatility-standardized residuals (configs/shared_vol_synthetic.yaml). Planted labels only.

    python -m src.tchin.rb.shared_vol [--time]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from joblib import Parallel, delayed

from src.tchin.hr.core import robust_scale, train_rows
from src.tchin.rb import bayes
from src.tchin.rb import panel_volatility as V
from src.tchin.rb import shared as H
from src.tchin.rb import stages as S
from src.tchin.rb.bank import shift
from src.tchin.rb.diagnose import clipped
from src.tchin.rb.pairs import Dictionary
from src.tchin.rb.transfer import own_inputs
from src.tchin.stdf import panel as P
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/shared_vol_synthetic.yaml"), Path("experiments/shared_vol_synthetic")


def config() -> tuple[dict, dict]:
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return c, yaml.safe_load(Path(c["base"]).read_text(encoding="utf-8"))


def expected_sd(hl: np.ndarray, noise: np.ndarray, member: np.ndarray, starts: list[int], c: dict) -> np.ndarray:
    """sd of the next day's own movement [A, n], from the first block start on. noise[:, t] is realized on day t + 1."""
    A, n = hl.shape
    x = [np.log(V.roll(hl, w) + V.FLOOR) for w in (22, 5, 1)]
    x[1] = np.where(np.isfinite(x[1]), x[1], x[0])
    x[2] = np.where(np.isfinite(x[2]), x[2], x[1])
    x, y2 = np.stack(x, -1), noise ** 2
    past = np.stack([shift(q, 1) for q in y2])
    month = pd.DataFrame(past.T).rolling(22, min_periods=11).mean().to_numpy().T
    good, out = np.isfinite(y2) & member & np.isfinite(x).all(-1), np.full((A, n), np.nan)
    for v, end in zip(starts, [*starts[1:], n], strict=True):
        i, t = np.nonzero(good[:, : v - 1])          # the label of day v - 1 ends on day v
        clip = np.quantile(x[i, t], c["clip"], axis=0)
        z = np.clip(x[i, t], *clip)
        m, s = z.mean(0), z.std(0)
        b, _ = V.fit(np.column_stack([np.ones(len(z)), (z - m) / s]), np.zeros(len(z)), y2[i, t], c["penalty"])
        f = np.exp(b[0] + (np.clip(x[:, v:end], *clip) - m) / s @ b[1:])
        old = month[:, :v]
        lo, hi = (np.full(A, q) for q in np.nanquantile(old, c["clip"]))
        for a in np.flatnonzero(np.isfinite(old).sum(1) >= 250):
            lo[a], hi[a] = np.nanmin(old[a]), np.nanmax(old[a])
        out[:, v:end] = np.sqrt(np.clip(f, np.maximum(c["limits"][0] * lo, V.FLOOR)[:, None], np.maximum(c["limits"][1] * hi, V.FLOOR)[:, None]))
    return pd.DataFrame(out.T).ffill().to_numpy().T


def labels(c: dict, base: dict) -> list[tuple]:
    """(signal, sharing, strength, draw): draw 0 uses the day signs of the seed, other draws have their own."""
    q = c["labels"]["proportional"]
    return [(*x, 0) for x in H.cells(base)] + [(s, "proportional", q["strength"], 0) for s in q["signals"]] + [("null", "none", 0.0, k) for k in range(1, c["labels"]["null_labels"])]


def plant(todo: list[tuple], noise: np.ndarray, member: np.ndarray, prim: list[dict], semi: np.ndarray, base: dict) -> tuple[np.ndarray, np.ndarray]:
    """(truth, label) [labels, A, n]."""
    sd = np.nanstd(np.where(member, noise, np.nan), axis=1)
    sig = {s: np.stack([H.signal(s, q) for q in prim]) for s in {x[1] for x in todo} - {"null"}}
    recent = np.stack([pd.Series(shift(q, 1)).rolling(60, min_periods=20).std().to_numpy() for q in noise])
    truth, label, per = [], [], len(todo) // len({x[0] for x in todo})
    for j, (seed, s, share, rho, draw) in enumerate(todo):
        u = H.day_signs(noise, np.random.default_rng(seed if draw == 0 else [seed, 1000 + draw]))
        f = 0.0 * noise
        if rho:
            k = H.coefficients("similar" if share == "proportional" else share, semi, base["sharing"]["similar"]["sd"], np.random.default_rng([seed, j % per]))
            shape = np.stack([H.unit(np.where(np.isfinite(r), q * r, np.nan)) for q, r in zip(sig[s], recent, strict=True)]) if share == "proportional" else sig[s]
            f = np.sqrt(rho) * sd[:, None] * k[:, None] * shape
        truth.append(np.nan_to_num(f))
        label.append(truth[-1] + np.sqrt(1 - rho) * u)
    return np.stack(truth), np.stack(label)


def moments(e: np.ndarray, rows: list[np.ndarray], Z: list[np.ndarray], v: int) -> dict:
    """Weighted moments of one label. e [stocks, days]: targets in the units that are learned."""
    x, scale = np.full((len(rows), v), np.nan), np.array([robust_scale(e[a, r]) for a, r in enumerate(rows)])
    for a, r in enumerate(rows):
        x[a, r] = e[a, r] / scale[a]
    corr = H.same_day(x)
    w = 1 / (1 + (np.isfinite(x).sum(0) - 1).clip(0) * corr)
    q = Z[0].shape[1]
    g, m, yy, n = np.zeros((len(rows), q, q)), np.zeros((len(rows), q)), 0.0, 0.0
    for a, r in enumerate(rows):
        z, t = Z[a][r], x[a, r]
        g[a], m[a] = z.T @ (w[r, None] * z), z.T @ (w[r] * t)
        yy, n = yy + float(w[r] @ (t * t)), n + w[r].sum()
    return {"g": g, "r": m, "yy": yy, "n": n, "scale": scale, "corr": corr, "samsung": x[0, rows[0]]}


def run(c: dict, base: dict, only: list[int] | None = None, windows: list[int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """``only``, ``windows``: a part of the labels and windows, to measure the time."""
    t0, d = time.perf_counter(), S.load()
    say = lambda *a: print(f"{time.perf_counter() - t0:7.0f}s", *a, flush=True)  # noqa: E731
    kit, p = S.Kit(d), P.load(d, base["panel"]["size"])
    member, step = p.rank <= base["panel"]["size"], d.cfg["grid"]["step"]
    noise = H.own_movement(d, p, member)
    enough = (np.isfinite(noise) & member).sum(1) >= base["panel"]["min_rows"]
    enough[0] = True
    hl = np.stack([V.high_low(pd.read_parquet(Path(d.cfg["panel"]["raw"]) / f"{s}.parquet"), d.dates) for s in p.symbols])
    sd = expected_sd(hl, noise, member, list(d.starts), c["sd"])
    keep = np.flatnonzero(enough)
    symbols, noise, member, raw, sd = [p.symbols[i] for i in keep], noise[keep], member[keep], p.raw[keep], sd[keep]
    prim = [own_inputs(kit, p.ret_sd_obs[i]) for i in keep]
    dc = [Dictionary(q, d.cfg["pairs"], drop=tuple(base["products"]["drop"])) for q in prim]
    ind = pd.read_parquet(d.cfg["panel"]["industries"]).drop_duplicates("symbol").set_index("symbol")["industry"].astype(str)
    semi = np.array([s == "005930" or "반도체" in ind.get(s, "") for s in symbols])
    todo = [(seed, *q) for seed in c["seeds"] for q in labels(c, base)]
    truth, label = plant(todo, noise, member, prim, semi, base)
    if only is not None:
        todo, truth, label = [todo[j] for j in only], truth[only], label[only]
    # REQ: the lower stage is the unchanged R0 procedure, fitted to every planted label
    say("stocks", len(keep), "labels", len(todo))
    base_fc = Parallel(n_jobs=H.JOBS)(delayed(H.quiet_r0)(d, raw[i], y[i]) for y in label for i in range(len(keep)))
    e = np.where(member, label - np.stack(base_fc).reshape(len(todo), len(keep), d.n), np.nan)
    say("R0 done")
    ok = np.isfinite(e)
    if (ok != ok[:1]).any() or not np.isfinite(sd[ok[0]]).all():
        raise ValueError("labels differ in their usable days, or a usable day has no expected sd")
    dev, dt = torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.float64
    k0_np, pair = bayes.shape(dc[0].diff, 1.0), dc[0].group
    k0, pair_t, cm = torch.tensor(k0_np, dtype=dt, device=dev), torch.tensor(pair, device=dev), base["models"]["shared"]
    blocks = [d.first_test + step * w for w in (windows or base["windows"])]
    s0 = {j for j, q in enumerate(todo) if q[1] == "null" or (q[2] == "similar" and q[3] == c["gates"]["finds"]["strength"] and q[1] in base["signals"]["in_list"])}
    fc = {m: np.full((len(todo), len(keep), len(blocks) * step), np.nan, np.float32) for m in ("S0", "S2", "P0", "P2", "alone", "alone_B2")}
    log, hier = [], d.cfg["bayes"]["hier"]
    for b, v in enumerate(blocks):
        rows = [train_rows(ok[0, i], v, 1) for i in range(len(keep))]
        need = min(base["panel"]["min_rows"], max(map(len, rows)))
        use = [i for i in range(len(keep)) if len(rows[i]) >= need]
        if 0 not in use:
            raise ValueError("Samsung has too few usable days")
        rows, out, at = [rows[i] for i in use], np.arange(v, v + step), slice(b * step, (b + 1) * step)
        Z = [S.scale_fill(clipped(dc[i].design(v), r), r) for i, r in zip(use, rows, strict=True)]
        side = torch.tensor(semi[use], device=dev)
        for tag, shared, pooled, one in (("vol", "S2", "P2", "alone_B2"), ("plain", "S0", "P0", "alone")):
            unit = sd[use] if tag == "vol" else np.ones((len(use), d.n))
            back = np.stack([np.minimum(unit[a, out], unit[a, r].max()) for a, r in enumerate(rows)])
            mo = [moments(e[j][use] / unit, rows, Z, v) for j in range(len(todo))]
            pick = [j for j in range(len(todo)) if tag == "vol" or j in s0]
            for first in range(0, len(pick), 5):
                idx = pick[first:first + 5]
                put = lambda k, idx=idx, mo=mo: torch.tensor(np.stack([mo[j][k] for j in idx]), dtype=dt, device=dev)  # noqa: E731
                args = (put("g"), put("r"), put("yy"), put("n"), pair_t, k0, side, cm)
                seed, steps = 1000 * b + idx[0] + (100000 if tag == "plain" else 0), cm["steps"]
                got = H.sample(*args, steps, seed)
                if float(got["rhat"].max()) > base["max_rhat"]:
                    steps *= 2
                    got = H.sample(*args, steps, seed + 500)
                coef = got["coef"].cpu().numpy()
                for q, j in enumerate(idx):
                    for a, i in enumerate(use):
                        fc[shared][j, i, at] = Z[a][out] @ coef[q, a] * mo[j]["scale"][a] * back[a]
                    log.append({"model": shared, "block": v, "label": j, "stocks": len(use), "same_day": mo[j]["corr"], "rhat": float(got["rhat"][q]), "steps": steps, "accept": float(got["accept"][q]), "restarted": float(got["restarted"][q]),
                                "w_group": float(got["scales"][q, -2]), "w_stock": float(got["scales"][q, -1])})
            for j, m in enumerate(mo):
                q = np.linalg.solve(m["g"].sum(0) / m["n"] + H.c_pen(base) * np.eye(len(pair)), m["r"].sum(0) / m["n"])
                for a, i in enumerate(use):
                    fc[pooled][j, i, at] = Z[a][out] @ q * m["scale"][a] * back[a]
            got = Parallel(n_jobs=H.JOBS)(delayed(bayes.hierarchical)(Z[0][rows[0]], m["samsung"], pair, k0_np, hier, d.cfg["seed"]) for m in mo)
            for j, q in enumerate(got):
                fc[one][j, 0, at] = Z[0][out] @ q["mean"] * mo[j]["scale"][0] * back[0]
            say("block", v, tag, "worst rhat", round(max(q["rhat"] for q in log if q["block"] == v and q["model"] == shared), 3))
        if only is None:
            (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
            np.savez(OUT / "artifacts" / "forecasts.npz", **fc, truth=truth.astype(np.float32), member=member, sd=sd)
    days = np.concatenate([np.arange(v, v + step) for v in blocks])
    return score(fc, truth[:, :, days], label[:, :, days], member[:, days], todo), pd.DataFrame(log), {"stocks": len(keep), "semiconductor": int(semi.sum()), "snapshot_sha256": d.sha256, "seconds": time.perf_counter() - t0}, fc


def score(fc: dict, truth: np.ndarray, label: np.ndarray, member: np.ndarray, todo: list[tuple]) -> pd.DataFrame:
    res = []
    for j, (seed, s, share, rho, draw) in enumerate(todo):
        for m, f in fc.items():
            for who, a in (("samsung", np.arange(len(member)) == 0), ("members", np.ones(len(member), bool))):
                see = member & a[:, None] & np.isfinite(f[j])
                if not see.any() or (who == "members" and m.startswith("alone")):
                    continue
                h, q = truth[j][see], f[j][see].astype(float)
                total = (h ** 2).sum()
                res.append({"seed": seed, "signal": s, "sharing": share, "strength": rho, "draw": draw, "model": m, "who": who, "recovery": 1 - ((h - q) ** 2).sum() / total if total > 0 else np.nan,
                            "correction_share": float(np.mean(q ** 2) / np.nanvar(label[j][see]))})
    return pd.DataFrame(res)


def judge(t: pd.DataFrame, c: dict, base: dict) -> dict:
    g, t = c["gates"], t[t["who"] == "samsung"]
    m = t[t["signal"] != "null"].pivot_table(index=["signal", "sharing", "strength", "seed"], columns="model", values="recovery")
    lv = m.index.get_level_values
    main = (lv("sharing") == "similar") & np.isclose(lv("strength"), g["finds"]["strength"])
    inside, other = m[main & lv("signal").isin(base["signals"]["in_list"])], m[main & lv("signal").isin(base["signals"]["other_shape"])]
    alone, prop = m[lv("sharing") == "samsung_only"], m[lv("sharing") == "proportional"]
    plus, null = (inside["S2"] - inside["alone"]).groupby("seed").mean(), t[t["signal"] == "null"].groupby("model")["correction_share"].mean()
    v = {"finds": inside["S2"].mean(), "sharing_helps": plus.mean(), "seeds_positive": int((plus > 0).sum()), "quiet": null["S2"], "samsung_only_minus_alone": (alone["S2"] - alone["alone"]).mean(),
         "other_shape": other["S2"].mean(), "proportional": prop["S2"].mean(), "minus_simple": (m["S2"] - m["P2"]).mean()}
    ok = {"finds": v["finds"] >= g["finds"]["at_least"], "sharing_helps": v["sharing_helps"] >= g["sharing_helps"]["at_least"] and v["seeds_positive"] >= g["sharing_helps"]["seeds_positive"],
          "quiet": v["quiet"] <= g["quiet"]["variance_of_correction_at_most"],
          "harmless": v["samsung_only_minus_alone"] >= g["harmless"]["samsung_only_minus_alone_at_least"] and v["other_shape"] >= g["harmless"]["other_shape_at_least"],
          "proportional": v["proportional"] >= g["proportional"]["at_least"], "not_worse_than_simple": v["minus_simple"] >= g["not_worse_than_simple"]["at_least"]}
    ok = {k: bool(x) for k, x in ok.items()}
    return {"values": {k: float(x) for k, x in v.items()}, "passed": ok, "all_passed": all(ok.values()), "quiet_by_model": null.to_dict()}


def main() -> int:
    c, base = config()
    if "--time" in sys.argv:   # a seed that is not scored; prints times only
        c["seeds"] = [99]
        _, log, info, _ = run(c, base, only=[0, 1, 2, 3, 4], windows=[0, 16])
        print(log[["model", "block", "stocks", "rhat", "steps", "accept"]].round(3).to_string(), info["seconds"])
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    t, log, info, _ = run(c, base)
    t.to_csv(OUT / "results.csv", index=False)
    log.to_csv(OUT / "sampler.csv", index=False)
    got = judge(t, c, base)
    mf.write_json(OUT / "manifest.json", {"written_at": mf.utc_now(), "config": c, "config_sha256": mf.sha256_lf(CONFIG), "base_sha256": mf.sha256_lf(Path(c["base"])), "code_sha256": mf.sha256_lf(Path(__file__)), "decision": got,
                                          "worst_rhat": float(log["rhat"].max()), **info, "scope": "planted labels on development days only; the locked period P is not used", "environment": mf.environment(), **mf.git_info()})
    print(json.dumps(got, indent=1))
    print(t[t["who"] == "samsung"].groupby(["sharing", "strength", "signal", "model"])["recovery"].mean().unstack().round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
