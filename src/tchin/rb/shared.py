"""Products of 50 stocks with one scale per pair for all of them: can sharing find what one stock cannot? Planted labels only.

    python -m src.tchin.rb.shared

theta_0 ~ N(0, K^-1), theta_group ~ N(theta_0, w1^2 K^-1), theta_stock ~ N(theta_group, w2^2 K^-1), coefficient = tau_pair x theta_stock,
K = I + kappa D'D. tau, w1, w2 half-normal. All coefficients are integrated out; tau, w1, w2 and the noise scale are sampled.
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
from src.tchin.rb import stages as S
from src.tchin.rb.bank import cum, shift
from src.tchin.rb.diagnose import clipped
from src.tchin.rb.pairs import Dictionary
from src.tchin.rb.transfer import own_inputs
from src.tchin.stdf import models as M
from src.tchin.stdf import panel as P
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/shared_pairs_synthetic.yaml"), Path("experiments/shared_pairs_synthetic")
JOBS = 12


# ------------------------------------------------------------------ planted labels


def own_movement(d, p: P.Panel, member: np.ndarray) -> np.ndarray:
    """Realized return minus past exposure x realized market and sector factor. Used as noise only."""
    y = p.y["CC"]
    f, which = P.factors(p, member, y, "loo")
    beta, _ = P.exposures(y, f, which, 1, d.cfg)
    return y - np.einsum("atk,akt->at", beta, f[which])


def day_signs(u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One random sign per day for all stocks: sizes and same-day dependence stay, the mean does not."""
    return u * rng.choice([-1.0, 1.0], u.shape[1])


def unit(x: np.ndarray) -> np.ndarray:
    """Limited to its 0.5% and 99.5% quantiles, mean 0 and sd 1 over all days. Defines the truth, never an input."""
    if np.isfinite(x).sum() < 250:
        return np.zeros(len(x))
    x = np.clip(x, *np.nanquantile(x, [0.005, 0.995]))
    return np.nan_to_num((x - np.nanmean(x)) / max(float(np.nanstd(x)), 1e-12))


def signal(name: str, q: dict[str, np.ndarray]) -> np.ndarray:
    """One planted signal from the inputs ``q`` of one stock."""
    a, b = {"leadlag": lambda: (shift(q["nvda"], 1), shift(q["usd_krw"], 5)), "leadlag_off": lambda: (shift(q["nvda"], 3), shift(q["usd_krw"], 8)),
            "shock": lambda: (shift(q["shock_nvda"], 1), q["usd_krw"]), "threshold": lambda: (shift(q["shock_nvda"], 1), q["usd_krw"]),
            "dependence": lambda: (q["drho_ss_sox"], cum(q["samsung"], 5)), "regime": lambda: (q["vix_level"], cum(q["samsung"], 5))}[name]()
    a, b = unit(a), unit(b)
    if name == "threshold":
        return unit(np.sign(a) * np.sign(b) * ((np.abs(a) > 1) & (np.abs(b) > 1)))
    return unit(b * np.where(a > 0, -1.0, 1.0)) if name == "regime" else unit(a * b)


def coefficients(sharing: str, semi: np.ndarray, sd: float, rng: np.random.Generator) -> np.ndarray:
    """Size of the signal in every stock; stock 0 (Samsung) is always 1."""
    if sharing == "samsung_only":
        return np.r_[1.0, np.zeros(len(semi) - 1)]
    c = (1 + sd * rng.standard_normal(len(semi))) / (1 + sd * rng.choice([-1.0, 1.0]))
    c[0] = 1.0
    return np.where(semi, c, 0.0) if sharing == "semiconductor_only" else c


def cells(c: dict) -> list[tuple[str, str, float]]:
    out = [("null", "none", 0.0)]
    out += [(s, "similar", r) for s in c["signals"]["in_list"] + c["signals"]["other_shape"] for r in c["strength"]]
    return out + [(s, k, c["sharing"][k]["strength"]) for k in ("semiconductor_only", "samsung_only") for s in c["sharing"][k]["signals"]]


# ------------------------------------------------------------------ the shared model


def root(k0: torch.Tensor, pair: torch.Tensor) -> torch.Tensor:
    """S with S S' = K^-1. K links only products of one pair, so S and the pair scales can be exchanged."""
    if bool((k0[pair[:, None] != pair[None]] != 0).any()):
        raise ValueError("K links products of different pairs")
    return torch.linalg.inv(torch.linalg.cholesky(k0)).T


def marginal(th: torch.Tensor, g: torch.Tensor, r: torch.Tensor, yy: torch.Tensor, n: torch.Tensor, pair: torch.Tensor,
             semi: torch.Tensor, want: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(log p(data | theta), conditional mean of every stock's coefficients), for designs already multiplied by ``root``.

    th [m, pairs + 3]: tau, w1 (group), w2 (stock), log sigma; the sign of a scale has no effect. g [m, A, q, q], r [m, A, q], yy, n [m].
    Written without dividing by a scale, so a spread of zero is an ordinary point.
    """
    tau, s2 = th[:, :-3][:, pair], (2 * th[:, -1]).exp()
    v1, v2 = (th[:, -3] ** 2)[:, None, None, None], (th[:, -2] ** 2)[:, None, None, None]
    one = torch.eye(len(pair), dtype=g.dtype, device=g.device)
    a = g * (tau[:, None, :, None] * tau[:, None, None, :] / s2[:, None, None, None])
    b = (r * tau[:, None] / s2[:, None, None])[..., None]

    def level(prec, h, v):   # integrates one level out: its share of log p, what it tells the level above, its factor
        c = torch.linalg.cholesky(one + v * prec)
        x = torch.cholesky_solve(torch.cat([prec, h], -1), c)
        up, uh = x[..., :-1], x[..., -1:]
        part = 0.5 * (v * h * uh).sum((1, 2, 3)) - c.diagonal(dim1=-2, dim2=-1).log().sum((1, 2))
        return part, (up + up.transpose(-1, -2)) / 2, uh, c

    p2, up, uh, c2 = level(a, b, v2)
    side = torch.stack([semi, ~semi]).to(g.dtype)
    h1 = torch.einsum("sa,maij->msij", side, uh)
    p1, up, uh, c1 = level(torch.einsum("sa,maij->msij", side, up), h1, v1)
    h0 = uh.sum(1, keepdim=True)
    p0, _, t0, _ = level(up.sum(1, keepdim=True), h0, torch.ones_like(v1))
    lp = p0 + p1 + p2 - n * th[:, -1] - 0.5 * yy / s2
    if not want:
        return lp, None
    t1 = torch.cholesky_solve(v1 * h1 + t0, c1)
    t2 = torch.cholesky_solve(v2 * b + t1[:, (~semi).long()], c2)
    return lp, t2[..., 0] * tau[:, None]


def sample(g: torch.Tensor, r: torch.Tensor, yy: torch.Tensor, n: torch.Tensor, pair: torch.Tensor, k0: torch.Tensor, semi: torch.Tensor,
           c: dict, steps: int, seed: int) -> dict:
    """Hamiltonian Monte Carlo on ``chains`` chains of every label. g [L, A, q, q], r [L, A, q], yy, n [L]. Returns posterior means [L, ...].

    Moves use single-precision gradients; every move is accepted or refused with the double-precision density, so the target is exact.
    """
    L, k, m, dev = len(g), c["chains"], int(pair.max()) + 1, g.device
    gen, S_ = torch.Generator(dev).manual_seed(seed), root(k0, pair)
    norm = lambda *s: torch.randn(s, dtype=g.dtype, device=dev, generator=gen)  # noqa: E731
    rep = lambda x: x.repeat_interleave(k, 0)  # noqa: E731
    big = (rep(S_.T @ g @ S_), rep(r @ S_), rep(yy), rep(n))
    small = tuple(x.float() for x in big)
    mid, width = 0.5 * (big[2] / big[3]).log(), (2 * big[3]) ** -0.5
    wide = torch.tensor([c["sigma_tau"]] * m + [c["spread"]] * 2, dtype=g.dtype, device=dev)
    # all coordinates have a standard normal prior (half-normal scales, sign ignored) except the noise scale, which is flat
    scales = lambda u: torch.cat([u[:, :-1] * wide.to(u), (mid.to(u) + width.to(u) * u[:, -1])[:, None]], 1)  # noqa: E731

    def density(u, data, want=False):
        lp, mean = marginal(scales(u), *data, pair, semi, want)
        return lp - 0.5 * (u[:, :-1] ** 2).sum(1), mean

    def slope(u):
        x = u.float().requires_grad_(True)
        with torch.enable_grad():
            return torch.autograd.grad(density(x, small)[0].sum(), x)[0].to(g.dtype)

    u = norm(L * k, m + 3)
    (lp, mean), gr = density(u, big, True), slope(u)
    burn, half = steps * c["burn"] // c["steps"], steps * c["burn"] // c["steps"] // 2
    size, sd = torch.full((L,), 0.2, dtype=g.dtype, device=dev), torch.ones(L, m + 3, dtype=g.dtype, device=dev)
    seen, total, one, two, chain, acc, moved = [], 0.0, 0.0, 0.0, 0, 0.0, 0.0
    for i in range(steps):
        e = (rep(size) * (0.8 + 0.4 * torch.rand(L * k, dtype=g.dtype, device=dev, generator=gen)))[:, None] * rep(sd)
        v0 = norm(L * k, m + 3)
        x, v, gx = u, v0 + 0.5 * e * gr, gr
        for j in range(c["leapfrog"]):
            x = x + e * v
            gx = slope(x)
            v = v + (1.0 if j < c["leapfrog"] - 1 else 0.5) * e * gx
        lq, mq = density(x, big, True)
        p = (lq - lp - 0.5 * (v ** 2 - v0 ** 2).sum(1)).nan_to_num(-1e9, -1e9, -1e9).clamp(max=0).exp()
        take = torch.rand(L * k, dtype=g.dtype, device=dev, generator=gen) < p
        u, lp, gr, mean = torch.where(take[:, None], x, u), torch.where(take, lq, lp), torch.where(take[:, None], gx, gr), torch.where(take[:, None, None], mq, mean)
        if i < burn:   # step size and widths are tuned here only
            size = size * ((p.view(L, k).mean(1) - 0.8) * 3 / (i % half + 5) ** 0.6).exp()
            seen.append(u.abs().view(L, k, -1))
            if i in (half // 2, half - 1):   # a start that was thrown where the density is e^-50 of the best chain begins again at a sound chain
                h = lp.view(L, k)
                good = (h > h.max(1, keepdim=True).values - 50).to(g.dtype)
                at = torch.where(good.bool(), torch.arange(k, device=dev), torch.multinomial(good, k, True, generator=gen)) + k * torch.arange(L, device=dev)[:, None]
                u, lp, gr, mean = (q[at.reshape(-1)] for q in (u, lp, gr, mean))
                moved = moved + (1 - good).sum(1)
            if i == half - 1:
                q = torch.stack(seen[half // 2:])
                sd = (q.var((0, 2)) + 1e-3).sqrt().clamp(0.05, 2.0)
                sd = sd / sd.mean(1, keepdim=True)
            continue
        t = scales(u)[:, :-1].abs()
        total, one, two, chain, acc = total + mean, one + t, two + t * t, chain + 1, acc + p
    avg, var = (one / chain).view(L, k, -1), ((two - one * one / chain) / (chain - 1)).view(L, k, -1).mean(1)
    return {"coef": (total / chain).view(L, k, *mean.shape[1:]).mean(1) @ S_.T, "scales": avg.mean(1), "chain_coef": (total / chain).view(L, k, *mean.shape[1:]) @ S_.T,
            "rhat": ((var + avg.var(1)) / var).sqrt().max(1).values, "accept": (acc / chain).view(L, k).mean(1), "restarted": moved}


def same_day(x: np.ndarray) -> float:
    """Mean correlation of the standardized residuals of two stocks on the same day, at least 0. x [A, n], NaN where not used."""
    k, s, q = np.isfinite(x).sum(0), np.nansum(x, 0), np.nansum(x * x, 0)
    return float(max(0.0, (s * s - q).sum() / max((k * (k - 1)).sum(), 1) / (np.nansum(x * x) / max(k.sum(), 1))))


# ------------------------------------------------------------------ the test


def quiet_r0(d, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    torch.set_num_threads(1)
    return M.r0(d, x, y, 1)


def run(c: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    t0, d = time.perf_counter(), S.load()
    say = lambda *a: print(f"{time.perf_counter() - t0:7.0f}s", *a, flush=True)  # noqa: E731
    if c["panel"]["root"] != d.cfg["panel"]["root"]:
        raise ValueError("another panel")
    kit = S.Kit(d)
    p = P.load(d, c["panel"]["size"])
    member, step = p.rank <= c["panel"]["size"], d.cfg["grid"]["step"]
    prim = [own_inputs(kit, x) for x in p.ret_sd_obs]
    dc = [Dictionary(q, d.cfg["pairs"], drop=tuple(c["products"]["drop"])) for q in prim]
    noise = own_movement(d, p, member)
    enough = (np.isfinite(noise) & member).sum(1) >= c["panel"]["min_rows"]
    enough[0] = True
    keep = np.flatnonzero(enough)
    symbols, noise, member = [p.symbols[i] for i in keep], noise[keep], member[keep]
    raw, prim, dc = p.raw[keep], [prim[i] for i in keep], [dc[i] for i in keep]
    ind = pd.read_parquet(d.cfg["panel"]["industries"]).drop_duplicates("symbol").set_index("symbol")["industry"].astype(str)
    semi = np.array([s == "005930" or "반도체" in ind.get(s, "") for s in symbols])
    sd = np.nanstd(np.where(member, noise, np.nan), axis=1)
    names = c["signals"]["in_list"] + c["signals"]["other_shape"]
    sig = {s: np.stack([signal(s, q) for q in prim]) for s in names}
    todo = [(seed, *q) for seed in c["seeds"] for q in cells(c)]
    truth, label = [], []
    for j, (seed, s, share, rho) in enumerate(todo):
        # the noise of a seed is the same for all of its labels, so signals are compared on equal days
        u = day_signs(noise, np.random.default_rng(seed))
        k = coefficients(share, semi, c["sharing"]["similar"]["sd"], np.random.default_rng([seed, j % len(cells(c))])) if rho else np.zeros(len(sd))
        f = np.sqrt(rho) * sd[:, None] * k[:, None] * (sig[s] if rho else 0.0 * noise)
        truth.append(np.nan_to_num(f))
        label.append(truth[-1] + np.sqrt(1 - rho) * u)
    say("stocks", len(keep), "semiconductor", int(semi.sum()), "labels", len(todo))
    # REQ: the lower stage is the unchanged R0 procedure, fitted to every planted label
    base = Parallel(n_jobs=JOBS)(delayed(quiet_r0)(d, raw[i], y[i]) for y in label for i in range(len(keep)))
    e = np.where(member, np.stack(label) - np.stack(base).reshape(len(todo), len(keep), d.n), np.nan)
    say("R0 done")
    dev, dt = torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.float64
    k0_np, pair_np = bayes.shape(dc[0].diff, 1.0), dc[0].group
    k0, pair = torch.tensor(k0_np, dtype=dt, device=dev), torch.tensor(pair_np, device=dev)
    blocks = [d.first_test + step * w for w in c["windows"]]
    fc = {m: np.full((len(todo), len(keep), len(blocks) * step), np.nan, np.float32) for m in ("shared", "samsung_alone", "pooled_ridge")}
    log, cm = [], c["models"]["shared"]
    ok = np.isfinite(e)
    if (ok != ok[:1]).any():
        raise ValueError("labels differ in their usable days")
    for b, v in enumerate(blocks):
        rows = [train_rows(ok[0, i], v, 1) for i in range(len(keep))]
        need = min(c["panel"]["min_rows"], max(len(q) for q in rows))
        use = [i for i in range(len(keep)) if len(rows[i]) >= need]
        if 0 not in use:
            raise ValueError(f"Samsung has {len(rows[0])} usable days before day {v}")
        out, Z, W = np.arange(v, v + step), {}, {}
        for i in use:
            Z[i] = S.scale_fill(clipped(dc[i].design(v), rows[i]), rows[i])
        scale = np.array([[robust_scale(e[j, i, rows[i]]) for i in use] for j in range(len(todo))])
        x = np.full((len(use), v), np.nan)
        g, r = np.zeros((len(todo), len(use), len(pair_np), len(pair_np))), np.zeros((len(todo), len(use), len(pair_np)))
        yy, n, corr = np.zeros(len(todo)), np.zeros(len(todo)), np.zeros(len(todo))
        for j in range(len(todo)):
            x[:] = np.nan
            for a, i in enumerate(use):
                x[a, rows[i]] = e[j, i, rows[i]] / scale[j, a]
            corr[j] = same_day(x)
            W[j] = 1 / (1 + (np.isfinite(x).sum(0) - 1).clip(0) * corr[j])
            for a, i in enumerate(use):
                z, w, t = Z[i][rows[i]], W[j][rows[i]], x[a, rows[i]]
                g[j, a], r[j, a] = z.T @ (w[:, None] * z), z.T @ (w * t)
                yy[j], n[j] = yy[j] + float(w @ (t * t)), n[j] + w.sum()
        side = torch.tensor(semi[use], device=dev)
        at = slice(b * step, (b + 1) * step)
        for first in range(0, len(todo), 5):
            idx = list(range(first, min(first + 5, len(todo))))
            put = lambda q, idx=idx: torch.tensor(q[idx], dtype=dt, device=dev)  # noqa: E731
            args = (put(g), put(r), put(yy), put(n), pair, k0, side, cm)
            got, steps = sample(*args, cm["steps"], 1000 * b + first), cm["steps"]
            if float(got["rhat"].max()) > c["max_rhat"]:
                got, steps = sample(*args, 2 * cm["steps"], 1000 * b + first + 500), 2 * cm["steps"]
            coef = got["coef"].cpu().numpy()
            for q, j in enumerate(idx):
                for a, i in enumerate(use):
                    fc["shared"][j, i, at] = Z[i][out] @ coef[q, a] * scale[j, a]
                log.append({"block": v, "label": j, "stocks": len(use), "same_day": corr[j], "rhat": float(got["rhat"][q]), "steps": steps, "accept": float(got["accept"][q]), "restarted": float(got["restarted"][q]),
                            "w_group": float(got["scales"][q, -2]), "w_stock": float(got["scales"][q, -1])})
        for j in range(len(todo)):
            q = np.linalg.solve(g[j].sum(0) / n[j] + c_pen(c) * np.eye(len(pair_np)), r[j].sum(0) / n[j])
            for a, i in enumerate(use):
                fc["pooled_ridge"][j, i, at] = Z[i][out] @ q * scale[j, a]
        hier = d.cfg["bayes"]["hier"]
        alone = Parallel(n_jobs=JOBS)(delayed(bayes.hierarchical)(Z[0][rows[0]], e[j, 0, rows[0]] / scale[j, 0], pair_np, k0_np, hier, d.cfg["seed"]) for j in range(len(todo)))
        for j, q in enumerate(alone):
            fc["samsung_alone"][j, 0, at] = Z[0][out] @ q["mean"] * scale[j, 0]
        (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
        np.savez(OUT / "artifacts" / "forecasts.npz", **fc, truth=np.stack(truth).astype(np.float32), member=member)
        say("block", v, "stocks", len(use), "worst rhat", round(max(q["rhat"] for q in log if q["block"] == v), 3))
    days = np.concatenate([np.arange(v, v + step) for v in blocks])
    res = []
    for j, (seed, s, share, rho) in enumerate(todo):
        f0, y = truth[j][:, days], label[j][:, days]
        for m, f in fc.items():
            see = member[:, days] & np.isfinite(f[j])
            for who, a in {"samsung": see[0], "members": see}.items():
                pick = (lambda q: q[0][a]) if who == "samsung" else (lambda q: q[a])  # noqa: B023
                if m == "samsung_alone" and who == "members":
                    continue
                h, ft = pick(f0), pick(f[j]).astype(float)
                res.append({"seed": seed, "signal": s, "sharing": share, "strength": rho, "model": m, "who": who, "recovery": 1 - ((h - ft) ** 2).sum() / (h ** 2).sum() if (h ** 2).sum() > 0 else np.nan,
                            "correction_share": float(np.mean(ft ** 2) / np.nanvar(pick(y)))})
    return pd.DataFrame(res), pd.DataFrame(log), {"stocks": len(keep), "semiconductor": int(semi.sum()), "snapshot_sha256": d.sha256, "seconds": time.perf_counter() - t0,
                                                 "strength_in_test_windows": {s: float(np.mean(q[0][days] ** 2)) for s, q in sig.items()}}


def c_pen(c: dict) -> float:
    return float(str(c["models"]["pooled_ridge"]).rsplit(" ", 1)[1])


def judge(t: pd.DataFrame, c: dict) -> dict:
    """The four gates, Samsung only, as fixed in the configuration."""
    g, t = c["gates"], t[t["who"] == "samsung"]
    m = t.pivot_table(index=["signal", "sharing", "strength", "seed"], columns="model", values="recovery")
    main = m.xs(("similar", g["finds"]["strength"]), level=("sharing", "strength"))
    inside, other = (main[main.index.get_level_values("signal").isin(c["signals"][k])] for k in ("in_list", "other_shape"))
    plus = (inside["shared"] - inside["samsung_alone"]).groupby("seed").mean()
    alone = m.xs("samsung_only", level="sharing")
    quiet = float(t[(t["signal"] == "null") & (t["model"] == "shared")]["correction_share"].mean())
    v = {"finds": float(inside["shared"].mean()), "sharing_helps": float(plus.mean()), "seeds_positive": int((plus > 0).sum()), "quiet": quiet,
         "samsung_only_minus_alone": float((alone["shared"] - alone["samsung_alone"]).mean()), "other_shape": float(other["shared"].mean())}
    ok = {"finds": v["finds"] >= g["finds"]["at_least"], "sharing_helps": v["sharing_helps"] >= g["sharing_helps"]["at_least"] and v["seeds_positive"] >= g["sharing_helps"]["seeds_positive"],
          "quiet": quiet <= g["quiet"]["variance_of_correction_at_most"],
          "harmless": v["samsung_only_minus_alone"] >= g["harmless"]["samsung_only_minus_samsung_alone_at_least"] and v["other_shape"] >= g["harmless"]["other_shape_at_least"]}
    return {"values": v, "passed": ok, "all_passed": all(ok.values())}


def main() -> int:
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    t, log, info = run(c)
    t.to_csv(OUT / "results.csv", index=False)
    log.to_csv(OUT / "sampler.csv", index=False)
    got = judge(t, c)
    mf.write_json(OUT / "manifest.json", {"written_at": mf.utc_now(), "config": c, "config_sha256": mf.sha256_lf(CONFIG), "decision": got, "worst_rhat": float(log["rhat"].max()), **info,
                                          "scope": "planted labels on development days only; the locked period P is not used", "environment": mf.environment(), **mf.git_info()})
    print(json.dumps(got, indent=1))
    print(t.groupby(["who", "sharing", "strength", "signal", "model"])["recovery"].mean().unstack().round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
