"""The parts of the diagnosis that are no variant of static F4."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.gl_chin_diagnosis import diagnose as dg
from src.tchin.gl import chin40 as ch
from src.tchin.gl import fd
from src.tchin.gl import run as g1
from src.tchin.gl import run_derived as rd
from src.tchin.model.temporal_basis import lag_basis
from src.tchin.ra import run as rr
from src.tchin.stdf import models as sm


def r0_forty(u) -> None:
    """The unchanged R0 procedure of Samsung: its own 15 inputs and the 40 columns, with and without the shrinkage lambda from past forecasts."""
    from types import SimpleNamespace

    n, w = len(u.d.dates), u.base["window"]
    grid = SimpleNamespace(**fd.r0_grid(n, w["first_test"], 5, w["step"], rr.load_config(Path("configs/ra_tchin_g22.yaml"))))
    me = np.flatnonzero(u.stock == u.d.store.target)
    day, store, out = u.day[me], u.inp.row[me], {}
    for j, h in enumerate(u.hs):
        y = np.full(n, np.nan)
        y[day] = u.y[store, j]
        for name, x in (("r0", u.r0_x[me]), ("r0_40", u.x[h][me][:, u.f4])):
            full = np.full((n, x.shape[1]), np.nan)
            full[day] = x
            mu, raw = sm.r0(grid, full, y, h, raw=True)
            out |= {f"{name}/{h}": mu[day], f"{name}_no_lambda/{h}": raw[day]}
    np.savez_compressed(dg.ART / "r0.npz", at=me, **out)


def trees(u) -> None:
    F, c = {}, rd.read("configs/fd_residual.yaml")["lgbm"]
    params = u.base["models"]["lgbm"]
    for k in (0, 4, 8, 12, 16):
        t = time.perf_counter()
        a, b = rd.bounds(u, k)
        masks = g1.label_masks(len(u.d.dates), a, u.base["window"]["search"], u.hs)
        new = np.flatnonzero((u.day >= a) & (u.day < b) & (u.member | u.samsung))
        for j, h in enumerate(u.hs):
            f, best = fd.boosted(u.x[h][:, u.f4], u.z[:, j], u.day, u.member, masks, j, new, params, c["trees"], 0)
            F[f"{k}/{h}"] = f.astype(np.float32)
        F[f"{k}/at"] = new
        print("lightgbm", k, best, round(time.perf_counter() - t), "s", flush=True)
    np.savez_compressed(dg.ART / "lgbm.npz", **F)


def lag_weights(x: torch.Tensor, fit: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """[p, 60] weight of each past day (0 = today) in the number that the encoder hands on, all scaling constants of chin40.paths and encode included."""
    psi = lag_basis(60, W.shape[1] - 1)[0].to(x.device, torch.float64)
    s = torch.nn.functional.conv1d(torch.nn.functional.pad(x.T[:, None], (59, 0)), psi.float().flip(0).T[:, None]).permute(2, 0, 1)
    K = torch.zeros((x.shape[1], 60), dtype=torch.float64, device=x.device)
    for j in range(x.shape[1]):
        v0, v = x[fit, j].double(), s[fit, j].double()
        sd0, sd = v0.std(unbiased=False), v.std(0, unbiased=False)
        a, b = (v0 - v0.mean()) / sd0, (v - v.mean(0)) / sd
        rho = (a[:, None] * b).mean(0)
        sd2, w = (b - a[:, None] * rho).std(0, unbiased=False), W[j].double()
        K[j] = (psi * (w[1:] / sd / sd2)).sum(1)
        K[j, 0] += (w[0] - (w[1:] * rho / sd2).sum()) / sd0
        z = w[0] * a + ((b - a[:, None] * rho) / sd2) @ w[1:]
        K[j] /= z.std(unbiased=False)
    return K


def rank(z: torch.Tensor) -> dict:
    """Effective number of independent columns: exp(entropy) and (sum e)^2 / sum e^2 of the eigenvalues of the correlation matrix."""
    c = torch.corrcoef(z.double().T).nan_to_num(0.0)
    e = torch.linalg.eigvalsh(c).clamp(min=0)
    q = e / e.sum()
    off = c[~torch.eye(len(c), dtype=torch.bool, device=c.device)].abs()
    return {"entropy_rank": float(torch.exp(-(q * (q + 1e-30).log()).sum())), "participation_rank": float(1 / (q**2).sum()), "pairs_above_0.9": int((off > 0.9).sum()) // 2, "mean_abs_correlation": float(off.mean())}


def latent(u, dev) -> None:
    names, rows, weights = [u.names[j] for j in u.f4], [], []
    for k in dg.WINDOWS:
        saved = json.loads((rd.OUT / f"artifacts/window_{k:02d}.json").read_text(encoding="utf-8"))["models"]
        for j, h in enumerate(u.hs):
            log = saved[f"temporal_F4/{h}"]
            if not log["log"]["encoder"]:
                rows.append({"window": k, "h": h, "moved": 0, "share": 1.0})
                continue
            P = rd.Problem(u, k, h, u.z[:, j], dev)
            x, every, fit = P.scaled("refit", u.f4), dg.every(P, "refit"), torch.as_tensor(P.mask["refit"], device=dev)
            used, W = torch.as_tensor(P.use, device=dev), torch.tensor([log["log"]["encoder"][n] for n in names], device=dev, dtype=torch.float32)
            z0, z1 = dg.inputs(P, "refit", u.f4), ch.encode(ch.paths(x, 60, 6, every)[used], W, fit)
            K = lag_weights(x, every, W)
            sm_ = torch.nn.functional.conv1d(torch.nn.functional.pad(x.T[:, None], (59, 0)).reshape(1, 40, -1), K.float().flip(1)[:, None], groups=40)[0].T[used]
            err = float((sm_[fit] - sm_[fit].mean(0) - z1[fit]).abs().max())
            me = torch.as_tensor(np.flatnonzero(u.samsung[P.row] & P.mask["refit"] | (u.samsung[P.row] & (P.day < P.start))), device=dev)
            ac = lambda z: ((z[me][1:] - z[me].mean(0)) * (z[me][:-1] - z[me].mean(0))).mean(0) / z[me].var(0)  # noqa: E731, B023
            moved = (W[:, 1:] != 0).any(1)
            c = torch.stack([torch.corrcoef(torch.stack([z0[fit, q], z1[fit, q]]))[0, 1] for q in range(40)])
            g = pd.DataFrame(log["table"]).set_index("name")["Global"].reindex(names).to_numpy()
            rows.append({"window": k, "h": h, "moved": int(moved.sum()), "share": log["log"]["encoder_share"], "kernel_error": err, **{f"static_{a}": b for a, b in rank(z0[fit]).items()}, **{f"temporal_{a}": b for a, b in rank(z1[fit]).items()},
                         "autocorrelation_static": float(ac(z0)[moved].mean()), "autocorrelation_temporal": float(ac(z1)[moved].mean()), "correlation_with_last_value": float(c[moved].mean())})
            for q in torch.nonzero(moved)[:, 0].tolist():
                a = K[q].abs() / K[q].abs().sum()
                weights.append({"window": k, "h": h, "variable": names[q], "beta": g[q], "correlation_with_last_value": float(c[q]), "day_0": float(a[0]), "days_1_4": float(a[1:5].sum()), "days_5_19": float(a[5:20].sum()), "days_20_59": float(a[20:].sum()), **{f"k{i}": float(v) for i, v in enumerate(K[q])}})
    pd.DataFrame(rows).to_csv(dg.OUT / "encoder_latent.csv", index=False)
    pd.DataFrame(weights).to_csv(dg.OUT / "encoder_lag_weights.csv", index=False)


# ------------------------------------------------------------------ the first encoder (free Adam steps), taken back from the transcript of 2026-12-28


def old_paths(x, days, q, fit):
    psi = lag_basis(days, q)[0].to(x.device, x.dtype)
    s = torch.nn.functional.conv1d(torch.nn.functional.pad(x.T[:, None], (days - 1, 0)), psi.flip(0).T[:, None])
    out = torch.cat([x[:, :, None], s.permute(2, 0, 1)], 2)
    f = out[fit].double()
    sd = f.std(0, unbiased=False)
    return ((out - f.mean(0)) / torch.where(sd > 1e-8, sd, torch.inf)).float()


def adam_steps(phi, W, B, pairs, d, fit, steps, rate, keep):
    p, at = W.shape[0], torch.nonzero(d.w > 0)[:, 0]
    beta, A = B[:p].float(), torch.zeros((p, p), device=W.device)
    A[pairs[0], pairs[1]] = B[p:].float()
    f, y, w, day, use = phi[at], d.y[at], d.w[at], d.day[at], fit[at]
    dw = torch.zeros(len(d.om), device=W.device).index_add(0, day, w)
    k = dw * (1 - d.om)
    W = W.clone().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=rate)
    for _ in range(steps):
        opt.zero_grad()
        z = ch.encode(f, W, use)
        e = y - z @ beta - ((z @ A) * z).sum(1)
        m = torch.zeros_like(dw).index_add(0, day, w * e) / dw.clamp(min=1e-30)
        g = dw * d.om
        mean = (g * m).sum() / g.sum()
        loss = (w * (e - mean) ** 2).sum() - (k * (m - mean) ** 2).sum()
        loss.backward()
        keep.append({"loss": float(loss), "gradient": float(W.grad.norm()), "gradient_on_market_columns": float(W.grad[torch.as_tensor(MARKET, device=W.device)].norm())})
        opt.step()
    return W.detach()


MARKET = np.zeros(40, bool)


def first_encoder(u, dev) -> None:
    global MARKET
    MARKET, k, h, rows = u.market, 16, 5, []
    pairs = dg.pair_sets(u, dev)["all"]
    for signal in ("S3a", "S0", "S1"):
        y, s, _ = dg.plant(u, signal, 31, 0.0 if signal == "S0" else 0.01)
        P = rd.Problem(u, k, h, y, dev)
        fit, used, at = torch.as_tensor(P.mask["refit"], device=dev), torch.as_tensor(P.use, device=dev), dg.test_rows(P)
        r = dg.fit(P, u.f4, pairs)
        on, truth = P.u.member[P.row[at]] & np.isfinite(P.label[at]), s[P.row[at]]

        def note(kind, step, z, B, m, my, W, **more):
            f = P.predict(z, pairs, B[:, None], m, my, torch.as_tensor(at, device=dev))[:, 0].cpu().numpy()  # noqa: B023
            rows.append({"signal": signal, "training": kind, "step": step, "miss": ((truth - f)[on] ** 2).sum(), "s2": (truth[on] ** 2).sum(), "f2": (f[on] ** 2).sum(), "y2": (P.label[at][on] ** 2).sum(),  # noqa: B023
                         "change_of_W": float((W - ch.first_weights(40, 7, dev)).norm()), "change_volume60": float((W - ch.first_weights(40, 7, dev))[[u.names[j] for j in u.f4].index("volume60")].norm()),
                         "change_market_columns": float((W - ch.first_weights(40, 7, dev))[torch.as_tensor(u.market, device=dev)].norm()), **more})

        for kind in ("free Adam steps", "group lasso steps"):
            phi = (old_paths if kind[0] == "f" else lambda x, d, q, f: ch.paths(x, d, q, f))(P.scaled("refit", u.f4), 60, 6, dg.every(P, "refit"))[used]
            W, B, z, m, my = ch.first_weights(40, 7, dev), r["B"][:, r["best"]], r["z"], r["m"], r["my"]
            note(kind, 0, z, B, m, my, W)
            for i in range(5 if kind[0] == "f" else 2):
                keep = []
                W = adam_steps(phi, W, B, pairs, P.part["refit"], fit, 20, 0.02, keep) if kind[0] == "f" else ch.improve(phi, W, z, B, pairs, P.part["refit"], fit, 0.45)[0]
                z = ch.encode(phi, W, fit)
                G, b, m, my, noise = ch.moments(z, pairs, P.part["refit"])
                B = ch.solve(G, b, noise, 40, [r["l1"]], [r["fraction"]])[0].flatten(1)[:, 0]
                more = {"loss_before": keep[0]["loss"], "loss_after": keep[-1]["loss"], "gradient_before": keep[0]["gradient"], "gradient_after": keep[-1]["gradient"], "gradient_on_market_columns": keep[0]["gradient_on_market_columns"]} if keep else {}
                note(kind, i + 1, z, B, m, my, W, **more)
    t = pd.DataFrame(rows)
    t["recovery"], t["size"] = 1 - t["miss"] / t["s2"].where(t["s2"] > 0), t["f2"] / t["y2"]
    t.to_csv(dg.OUT / "first_encoder.csv", index=False)
    print(t.drop(columns=["miss", "s2", "f2", "y2"]).round(5).to_string())


def run(u, dev) -> None:
    for f in (lambda: r0_forty(u), lambda: latent(u, dev), lambda: first_encoder(u, dev), lambda: trees(u)):
        t = time.perf_counter()
        f()
        print(round(time.perf_counter() - t), "s", flush=True)
