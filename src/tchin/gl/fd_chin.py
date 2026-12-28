"""CHIN for the stock part of B and for the residual of R0 (configs/fd_chin.yaml).

    python -m src.tchin.gl.fd_chin --synthetic    planted signals, the gates of configs/fd_residual.yaml
    python -m src.tchin.gl.fd_chin                realized returns beside the finished models

Research evaluation, not an order path.
"""
# REQ: SPEC-§2.2-01, SPEC-§1.2-06, SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-04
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

from src.tchin.gl import own as ow
from src.tchin.gl import run as g1
from src.tchin.gl import run_ds as ds
from src.tchin.gl import run_fd as rf
from src.tchin.gl import sense as se
from src.tchin.gl.data import load
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/fd_chin.yaml"), Path("experiments/fd_chin")


def design(name: list[str], x: np.ndarray, series: list[str], level: list[str], c: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """([n, A] columns, [A] block of each, names of the blocks)."""
    col = lambda q: x[:, name.index(q)]  # noqa: E731
    out, group, blocks = [], [], []

    def add(block: str, columns: list[np.ndarray]) -> None:
        group.extend([len(blocks)] * len(columns)), blocks.append(block), out.extend(columns)

    for b, q in c["own_blocks"].items():
        add(f"own {b}", [col(v) for v in q])
    s = c["series_blocks"]
    state = [col(k) - m for k, m in s["state"].items()]
    for q in series + level:
        moves = [col(f"{q}_move{w}") for w in s["move"]]
        add(f"{q} move", moves)
        if q in level:
            continue
        add(f"{q} sensitivity", [x[:, i] for i, k in enumerate(name) if k.startswith((f"{q}_corr", f"{q}_beta")) and "_x_" not in k])
        r = [col(f"{q}_corr{w}_lag{g}") for w, g in s["sensitivity_in_products"]]
        add(f"{q} sensitivity x move", [a * m for a in r for m in moves])
        add(f"{q} state x move", [a * m for a in state for m in moves])
        add(f"{q} state x sensitivity x move", [t * a * m for t in state for a in r for m in moves])
    return np.column_stack(out).astype(np.float32), np.array(group), blocks


def scaled(x: np.ndarray, fit: np.ndarray, device, size: int = 100) -> torch.Tensor:
    """``sense.scaled`` in groups of columns, to fit the memory of the GPU."""
    out, at = torch.empty(x.shape, device=device), torch.as_tensor(fit, device=device)
    for i in range(0, x.shape[1], size):
        out[:, i : i + size] = se.scaled(torch.as_tensor(x[:, i : i + size], device=device), at)
    return out


def noise(z: torch.Tensor, y: torch.Tensor, g: torch.Tensor, day: torch.Tensor, om: torch.Tensor, lag: int, size: int = 200, weighted: bool = False) -> torch.Tensor:
    """[A] Bartlett variance of the daily scores of the loss: covariance within the day + omega x product of the day means."""
    used = g > 0
    days = day[used].unique()
    ym = se.day_means(y[:, None], g, day, len(om))[0][days]
    d = se.day_means(y[:, None], g, day, len(om))[1][days]
    wt = d / d.mean() if weighted else torch.ones_like(d)      # weight of the day in the loss, mean one
    p, out, T = om[days] * wt, [], len(days)
    for i in range(0, z.shape[1], size):
        a = z[:, i : i + size]
        xm, xy = se.day_means(a, g, day, len(om))[0][days], se.day_means(a * y[:, None], g, day, len(om))[0][days]
        mx, my = (p @ xm) / p.sum(), (p @ ym) / p.sum()
        e = wt[:, None] * (xy - xm * ym) + p[:, None] * (xm - mx) * (ym - my)
        e = e - e.mean(0)
        v = (e**2).sum(0)
        for k in range(1, min(lag, T - 1) + 1):
            v += 2 * (1 - k / (lag + 1)) * (e[k:] * e[:-k]).sum(0)
        out.append(v.clamp(min=0) / T)
    return torch.cat(out)


@torch.no_grad()
def window(u: rf.Setup, x: np.ndarray, group: np.ndarray, blocks: list[str], k: int, Zs: dict[str, np.ndarray], purges: list[int], device, c: dict) -> tuple[dict, dict]:
    """{model: [rows, L]} for the days of window k and "at"."""
    start, end = rf.bounds(u, k)
    n, search, v4 = len(u.d.dates), u.base["window"]["search"], u.c["loss"]["variances"]
    masks, keep = g1.label_masks(n, start, search, purges), u.day < end
    day, member, fr = u.day[keep], u.member[keep], c["penalties_over_smallest_zero_penalty"]
    D, gr, base = torch.as_tensor(day, device=device), torch.as_tensor(group, device=device), u.pick("E2")[0]
    test = np.flatnonzero(day >= start)
    out, log, pick = {"at": np.flatnonzero(keep)[test]} | {m: np.zeros((len(test), len(purges))) for m in Zs}, {}, {}

    def fit(z, z2, Z, part, q, fractions):
        v = Z[keep, q]
        ok = member & masks[part][day, q] & np.isfinite(v)
        g = np.where(ok, 1 / np.maximum(np.bincount(day[ok], minlength=n), 1)[day], 0.0)
        weight = getattr(u, "time_weight", None)      # configs/fd_recency.yaml
        if weight:
            g = g * weight(start - search if part == "fit" else start)[day]
        y, g = (torch.as_tensor(a, device=device, dtype=torch.float32) for a in (np.where(ok, v, 0.0), g / g.sum()))
        split = se.fold_variances(z2, y, D, g > 0, np.arange(z2.shape[1]), purges[q], v4["fold"], v4["alpha"], n)     # as the ridge: errors of a plain E2
        om = se.omega(*split, torch.bincount(D[g > 0], minlength=n))
        G, b, mx, my = se.gram(z, y, g, D, om)
        w = ow.block_weights(noise(z, y, g, D, om, 2 * purges[q], weighted=bool(weight)), gr)
        B, info = ow.path(G, b, gr, fractions, weight=w)
        return B, my - mx @ B, split, info

    for part, stop in (("fit", start - search), ("refit", start)):
        z = scaled(x[keep], member & (day < stop), device)
        z2 = se.scaled(torch.as_tensor(u.inp.x[keep][:, base], device=device), torch.as_tensor(member & (day < stop), device=device))
        for m, Z in Zs.items():
            for q in range(len(purges)):
                if part == "refit" and pick[m, q] is None:
                    log[f"{m}/{q}"] = {"penalty": None, "blocks": []}
                    continue
                B, a, split, info = fit(z, z2, Z, part, q, fr if part == "fit" else fr[: pick[m, q] + 1])
                if part == "fit":
                    v = Z[keep, q]
                    at = torch.as_tensor(np.flatnonzero(member & masks["search"][day, q] & np.isfinite(v)), device=device)
                    e = torch.as_tensor(v[at.cpu().numpy()], device=device)[:, None] - torch.cat([a + z[at].double() @ B, torch.zeros((len(at), 1), device=device, dtype=torch.float64)], 1)
                    i = se.choose(*se.day_errors(e, D[at], *split), purges[q])
                    pick[m, q] = None if i == len(fr) else i
                else:
                    f = B[:, -1]
                    out[m][:, q] = (a[-1] + z[torch.as_tensor(test, device=device)].double() @ f).cpu().numpy()
                    size = ow.norms(f, gr, len(blocks))
                    log[f"{m}/{q}"] = {"penalty": fr[pick[m, q]], "blocks": {blocks[i]: round(float(size[i]), 4) for i in torch.nonzero(size)[:, 0].tolist()}, "gap": info[-1]["gap"]}
        del z, z2
        torch.cuda.empty_cache()
    return out, log


def prepare():
    from src.tchin.models.baselines.deep import resolve_device

    c, (rule, base, target, given) = yaml.safe_load(CONFIG.read_text(encoding="utf-8")), rf.read_config()
    d, _ = load(base)
    assert d.dates[-1] < pd.Timestamp(rule["locked_from"])  # REQ: SPEC-§8.1-04
    u = rf.Setup(d, rule, base, target, given)
    g = given["inputs"]
    x, group, blocks = design(u.inp.name, u.inp.x, [*g["macro"], *g["index"]], list(g["level"]), c)
    print("design", x.shape, "blocks", len(blocks), flush=True)
    return c, u, x, group, blocks, resolve_device()


def stamp(u) -> dict:
    return {**rf.stamp(u), "chin_config_sha256": mf.sha256_lf(CONFIG), "chin_code_sha256": mf.sha256_lf(Path("src/tchin/gl/fd_chin.py"))}


def synthetic(c, u, x, group, blocks, device) -> dict:
    y = u.rule["synthetic"]
    rf.signals_ready(u)
    cells = [(q, r) for q in y["draws"] for r in (*y["signals"], "none")]
    made = [rf.planted(u, r, q) for q, r in cells]
    z, part, Zm = (np.column_stack([m[i] for m in made]) for i in range(3))
    purges, j = [y["horizon"]] * len(cells), u.hs.index(y["horizon"])
    r0, row = np.nan_to_num(rf.r0_forecasts(u, z, purges, u.trained)), u.inp.row
    Zu, Zc, parts, logs, rows = (z - u.b[:, [j]] * Zm[u.d.store.day])[row], rf.residual_label(u, z, r0), {}, {}, []
    for k in sorted({q for w in y["windows"] for q in (w - 1, w)}):
        t = time.perf_counter()
        parts[k], logs[str(k)] = window(u, x, group, blocks, k, {"C_chin": Zc} | ({"B_chin": Zu} if k in y["windows"] else {}), purges, device, c)
        print("window", k, round(time.perf_counter() - t), "s", flush=True)
    C = rf.shrink(u, parts, Zc, purges, "C_chin")[0]
    for k in y["windows"]:
        at, (a, b) = parts[k]["at"], rf.bounds(u, k)
        masks = g1.label_masks(len(u.d.dates), a, u.base["window"]["search"], purges)
        from src.tchin.gl import fd

        m = np.column_stack([fd.market_ridge(u.day_x, Zm[:, q], masks, q, np.arange(a, b), u.c["ridge"]["alphas"])[0][u.day[at] - a] for q in range(len(cells))])
        f = {"B_chin": u.b[row[at]][:, [j]] * m + parts[k]["B_chin"], "C_chin": C[k]}
        for q, (draw, signal) in enumerate(cells):
            v, s = z[row[at], q], part[row[at], q]
            ok = np.isfinite(v) & u.member[at]
            rows += [{"model": n, "draw": draw, "signal": signal, "window": k, "miss": ((s - e[:, q])[ok] ** 2).sum(), "s2": (s[ok] ** 2).sum(), "f2": (e[ok, q] ** 2).sum(), "y2": (v[ok] ** 2).sum()} for n, e in f.items()]
    t = pd.DataFrame(rows)
    g = t.groupby(["signal", "model"])[["miss", "s2", "f2", "y2"]].sum()
    g["recovery"], g["size"] = np.where(g["s2"] > 0, 1 - g["miss"] / g["s2"].where(g["s2"] > 0), np.nan), g["f2"] / g["y2"]
    ok = {m: {"quiet": bool(g.loc[("none", m), "size"] <= y["gates"]["quiet"]), "recovery": bool(g.loc[(y["gates"]["signal"], m), "recovery"] >= y["gates"]["recovery"])} for m in ("B_chin", "C_chin")}
    v = {"gates": ok, "scored": [m for m in ok if all(ok[m].values())]}
    t.to_csv(OUT / "synthetic_windows.csv", index=False)
    g.to_csv(OUT / "synthetic.csv")
    mf.write_json(OUT / "synthetic.json", {"verdict": v, "logs": logs, **stamp(u)})
    print(g[["recovery", "size"]].round(5).unstack(0).to_string(), "\n", json.dumps(v))
    return v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.synthetic:
        j = json.loads((OUT / "synthetic.json").read_text(encoding="utf-8")) if (OUT / "synthetic.json").exists() else {}
        if j.get("chin_config_sha256") != mf.sha256_lf(CONFIG) or not j["verdict"]["scored"]:
            print("no model passed the planted test with these rules; realized returns are not used")
            return 1
        names = j["verdict"]["scored"]
    if not json.loads((rf.OUT / "manifest.json").read_text(encoding="utf-8"))["verdict"]["chin_starts"]:
        print("the start rule does not hold")
        return 1
    c, u, x, group, blocks, device = prepare()
    if a.synthetic:
        synthetic(c, u, x, group, blocks, device)
        return 0
    art, w = OUT / "artifacts", u.base["window"]
    art.mkdir(parents=True, exist_ok=True)
    done, row = np.load(rf.OUT / "artifacts" / "final.npz"), u.inp.row
    mu = np.load(rf.OUT / "artifacts" / "r0.npz")["mu"]
    r0 = np.where(np.isfinite(mu), (mu - u.mean) / u.unit, 0.0)
    label = {"B_chin": u.zu[row], "C_chin": rf.residual_label(u, (u.y - u.mean) / u.unit, r0)}
    key, parts, logs = mf.sha256_lf(CONFIG) + mf.sha256_lf(rf.CONFIG), {}, {}
    last = (len(u.d.dates) - 1 - w["first_test"]) // w["step"]
    for k in range(-1, last + 1):
        npz, js = art / f"window_{k:02d}.npz", art / f"window_{k:02d}.json"
        if not js.exists():
            t = time.perf_counter()
            some, log = window(u, x, group, blocks, k, {m: label[m] for m in names if k >= 0 or m == "C_chin"}, u.hs, device, c)
            np.savez_compressed(npz, **some)
            js.write_text(json.dumps({"key": key, "log": log}), encoding="utf-8")
            print("window", k, round(time.perf_counter() - t), "s", flush=True)
        q = json.loads(js.read_text(encoding="utf-8"))
        if q["key"] != key:
            raise SystemExit(f"{js} belongs to other rules")
        z = np.load(npz)
        parts[k], logs[k] = {m: z[m] for m in z.files}, q["log"]
    at, F = done["at"], {m: done[m] for m in done.files if m != "at"}
    assert np.array_equal(at, np.concatenate([parts[k]["at"] for k in range(last + 1)]))
    if "B_chin" in names:
        F["B_chin"] = F["KOSPI_only"] + np.concatenate([parts[k]["B_chin"] for k in range(last + 1)])
    if "C_chin" in names:
        f, logs["alpha"] = rf.shrink(u, parts, label["C_chin"], u.hs, "C_chin")
        F["C_chin"] = F["R0"] + np.concatenate([f[k] for k in range(last + 1)])
    split, tests, rows = w["first_test"] + 8 * w["step"], u.rule["judgement"]["tests"], []
    for j, h in enumerate(u.hs):
        loss = ds.day_losses(u, at, F, u.z[row], j)
        for m in names:
            rows += [ds.compare(loss, m, q, h, split, tests) for q in ("R0", "past_mean", m[0], m[0] + "_plain", m[0] + "_lgbm") if q in loss]
    t = pd.DataFrame(rows)
    scores, cash = ds.samsung(u, at, {m: F[m] for m in names})
    verdict = {"stocks": {m: rf.stocks_pass(t, m) for m in names}, "samsung": {m: ds.gate_2(scores, m, u.hs) for m in names}}
    used = pd.Series([b for k in range(last + 1) for v in logs[k].values() for b in v["blocks"]], dtype=object).value_counts()
    for name, table in {"stocks": t, "samsung": scores, "money": cash, "blocks": used.rename_axis("block").reset_index(name="times_used")}.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    np.savez_compressed(art / "final.npz", at=at, **{m: F[m] for m in names})
    mf.write_json(OUT / "manifest.json", {"verdict": verdict, "logs": {str(k): v for k, v in logs.items()}, "fits": (last + 1) * len(u.hs) * len(names), **stamp(u)})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
    print(t.round(5).to_string(index=False), "\n", scores.round(4).to_string(index=False), "\n", cash.round(3).to_string(index=False), "\n", used.head(25).to_string(), "\n", json.dumps(verdict))
    return 0


if __name__ == "__main__":
    sys.exit(main())
