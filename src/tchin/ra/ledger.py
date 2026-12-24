"""Contextual additive ledger, masking sensitivity and attention diagnostics (RA-SPEC §7.1, RA-PAPER §6.1).

    mu = m + lam_L * l + lam_C * b + lam_C * sum_j a_j + lam_C * sum_jk I_jk

With a contextual gate every pair term also depends on all variables, so this is a *contextual* ledger: neither a
pure functional ANOVA nor a causal attribution. Attention weights are diagnostics, not importances.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from torch.func import functional_call

from src.tchin.ra.features import StageData
from src.tchin.ra.training import Ensemble

NOTE = "contextual additive ledger; not a functional ANOVA or a causal attribution"


def _member(ens: Ensemble, i: int) -> dict:
    return {k: v[i] for k, v in ens.params.items()} | {k: v[i] for k, v in ens.buffers.items()}


class _Terms(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, *args):
        return self.net.terms(*args)


def _args(ens: Ensemble, data: StageData, rows: np.ndarray):
    patches = ens.cfg.patches if ens.cfg.encoder != "none" else None
    return data.batch(torch.as_tensor(rows, device=ens.device), ens.cfg.r, patches)


@torch.no_grad()
def ledger(ens: Ensemble, i: int, data: StageData, rows: np.ndarray, names: list[str], m: float, s: float,
           lam_l: float, lam_c: float, out: int = 0, linear: np.ndarray | None = None) -> pd.DataFrame:
    """One row per origin and term, in log-return units. ``linear`` [rows, Z]: terms of a staged linear branch."""
    ens.net.eval()
    t = functional_call(_Terms(ens.net), {f"net.{k}": v for k, v in _member(ens, i).items()}, _args(ens, data, rows))
    parts = {("anchor", "historical_mean"): np.full(len(rows), m)}
    lin = t["linear"][:, out].double().cpu().numpy() if "linear" in t else linear
    if lin is not None:
        parts |= {("linear", n): lam_l * s * lin[:, k] for k, n in enumerate(data.z_names)}
    parts[("chin_level", "b")] = np.full(len(rows), lam_c * s * float(t["b"][out]))
    main = t["main"][:, out].double().cpu().numpy()
    parts |= {("main", g): lam_c * s * main[:, j] for j, g in enumerate(names)}
    pair, gate = (t[k][:, out].double().cpu().numpy() for k in ("pair", "gate"))
    pairs = ens.buffers["pairs"][i].cpu().numpy()
    parts |= {("pair", f"{names[a]}*{names[b]}"): lam_c * s * pair[:, e] for e, (a, b) in enumerate(pairs)}
    if "triple" in t:
        tri = t["triple"][:, out].double().cpu().numpy()
        parts |= {("triple", "*".join(names[j] for j in x)): lam_c * s * tri[:, e]
                  for e, x in enumerate(ens.buffers["triples"][i].cpu().numpy())}
    df = pd.DataFrame({k: v for k, v in parts.items()}, index=pd.Index(rows, name="pos"))
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=["kind", "term"])
    long = df.stack(["kind", "term"], future_stack=True).rename("value").reset_index()
    g = pd.DataFrame(gate, index=df.index, columns=[f"{names[a]}*{names[b]}" for a, b in pairs])
    g = g.rename_axis(columns="term").stack().rename("gate").reset_index()
    return long.merge(g.assign(kind="pair"), on=["pos", "kind", "term"], how="left")


def check_sum(led: pd.DataFrame, mu: pd.Series, atol: float = 1e-6) -> float:
    """Largest |sum of all terms - mu|; raises when the ledger is not complete."""
    gap = float((led.groupby("pos")["value"].sum() - mu).abs().max())
    if not gap <= atol:
        raise ValueError(f"the ledger misses the forecast by {gap}")
    return gap


@torch.no_grad()
def lag_ledger(ens: Ensemble, i: int, data: StageData, rows: np.ndarray, names: list[str], out: int = 0) -> pd.DataFrame:
    """Linear part of each main effect by lag window, in units of s (the tanh part has no unique lag split)."""
    u = data.u[ens.cfg.r][torch.as_tensor(rows, device=ens.device)]
    v = (u * ens.params["main_lin"][i][out]).double().cpu().numpy()
    from src.tchin.ra.basis import WINDOWS

    n, p, r = v.shape
    idx = pd.MultiIndex.from_product([rows, names, [f"{w}d" for w in WINDOWS[ens.cfg.r]]], names=["pos", "group", "lag"])
    return pd.Series(v.reshape(n * p * r), index=idx, name="value").reset_index()


@torch.no_grad()
def masking_sensitivity(ens: Ensemble, data: StageData, rows: np.ndarray, names: list[str],
                        shortcut_of: dict[str, list[int]]) -> pd.DataFrame:
    """Mean |change of l + f| (units of s) after hiding one group everywhere and rerunning the whole forward pass.

    ``shortcut_of``: group -> columns of z computed from it. Hidden inputs take the training mean (0) and their
    tokens become invalid. The market summary is hidden through its context groups' coordinates.
    """
    base = sum(ens.predict(data, rows))
    out = []
    context = shortcut_of.get("_context", [])
    for j, g in enumerate(names):
        z, u, mk = data.z.clone(), {k: v.clone() for k, v in data.u.items()}, data.market.clone()
        z[:, shortcut_of.get(g, [])] = 0
        for v in u.values():
            v[:, j] = 0
        if j in context:
            mk[:, context.index(j)] = 0
        if g == "vix":
            mk[:, len(context)] = 0
        if g == "samsung":
            mk[:, len(context) + 1] = 0
        ok = {k: v.clone() for k, v in data.token_ok.items()}
        for v in ok.values():
            v[:, j] = False
        d = sum(ens.predict(replace(data, z=z, u=u, market=mk, token_ok=ok), rows)) - base
        out.append({"group": g, **{f"member{i}": float(np.abs(d[i]).mean()) for i in range(len(d))}})
    return pd.DataFrame(out)


@torch.no_grad()
def attention_maps(ens: Ensemble, i: int, data: StageData, rows: np.ndarray) -> dict[str, np.ndarray]:
    """Average attention of the first block, a diagnostic only. {"time": [T, T], "variable": [p, p]}"""
    net, state = ens.net.eval(), _member(ens, i)
    seen: dict[str, np.ndarray] = {}
    block = net.encoder.block if hasattr(net.encoder, "block") else net.encoder.blocks[0]

    def hook(name):
        def f(mod, args, kwargs, _out):
            _, w = torch.nn.MultiheadAttention.forward(mod, *args, **{**kwargs, "need_weights": True})
            ok = ~kwargs["key_padding_mask"]
            q = ok.unsqueeze(-1).to(w.dtype)
            if name not in seen:
                seen[name] = ((w * q).sum(0) / q.sum(0).clamp(min=1)).double().cpu().numpy()
        return f

    handles = [getattr(block, a).register_forward_hook(hook(n), with_kwargs=True)
               for a, n in (("at", "time"), ("av", "variable")) if hasattr(block, a)]
    try:
        functional_call(net, state, _args(ens, data, rows))
    finally:
        for h in handles:
            h.remove()
    return seen
