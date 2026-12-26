"""RB-HR-CHIN on realized returns of the development windows (RB-SPEC §8, §9). Run after rb/synthetic.py.

    python -m src.tchin.rb.evaluate

Rules are fixed in configs/rb_hr_chin.yaml. Research evaluation, not an order path. Taxes and dividends are not included.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.tchin.evaluation import calibration as cal
from src.tchin.evaluation.bootstrap import block_bootstrap_ci, hac_mean_test
from src.tchin.hr.core import robust_scale, train_rows
from src.tchin.ra import linear as ln
from src.tchin.ra import run as rr
from src.tchin.rb import bayes, transfer
from src.tchin.rb import stages as S
from src.tchin.stdf import models as M
from src.tchin.stdf import report as R
from src.tchin.train import manifest as mf

OUT, SYN = Path("experiments/rb_hr_chin"), Path("experiments/rb_hr_chin_synthetic")
FLOW = Path("data/clean/s0_v4_flow/dataset.parquet")
COMPARE = [("E1", "A-raw"), ("E1-beta", "E1"), ("E2", "E2-exact"), ("E3-shrunk", "E3"), ("E4", "D-raw"), ("E4+raw", "D-raw"), ("E5-all", "E5-raw"),
           ("E5", "E0"), ("E5-P", "E5"), ("E5-P-static", "E5"), ("E5-P", "E5-P-static"), ("E5-P", "E5-P-window"), ("E6-M", "E5"), ("E6-M-net", "E5"),
           ("E6-P", "E5-P"), ("E6-P-gate", "E5-P"), ("E7-1", "E5"), ("E7-1", "E7-0"), ("E7-1-hier", "E7-0"), ("E7-1-mode", "E7-1-hier"),
           ("E7-1-het", "E7-1"), ("E7-1-hier", "E5"), ("E7-2", "E7-2-own"), ("E7-2", "E7-2-zero"), ("E7-2", "E0"), ("E8-flow", "E0"), ("E8-volume", "E0")]
SHOWN = ["E0", "E1", "E2", "E3", "E4", "E5", "E5-all", "E5-P", "E5-P|E0", "E6-M", "E6-M-net", "E6-P", "E6-P-gate", "E7-1", "E7-1|E0", "E7-1-hier",
         "E7-2", "E8-flow", "E8-volume"]


class Book:
    def __init__(self, d):
        self.d, self.mu, self.st, self.seconds = d, {}, {}, {}
        self.h = {**d.cfg["targets"], "h5": 5, "h20": 20, "h60": 60, "h120": 120}
        self.lvl = {k: M.level(d, d.y[k], h) for k, h in self.h.items()}

    def stage(self, t: str, name: str, base: str, fit: S.Fit, controls: bool = False) -> None:
        y, h, b, lvl = self.d.y[t][None], self.h[t], self.mu[t, base][None], self.lvl[t][None]
        st = S.finish(self.d, name, y, h, b, lvl, fit)
        self.st[t, name] = (fit, st, base)
        self.mu[t, name] = st.served[0]
        self.mu[t, name + "|raw"] = b[0] + np.nan_to_num(st.d[0])  # before calibration; the base where nothing is fitted yet
        for m in ("fixed", "se0") if controls else ():
            self.mu[t, f"{name}|{m}"] = S.finish(self.d, name, y, h, b, lvl, fit, m).served[0]


def flows(d) -> np.ndarray:
    """Foreign, institution and pension net buying of Samsung (published after the close), 1/5/20 days, from the flow snapshot."""
    f = pd.read_parquet(FLOW).set_index("trade_date").reindex(d.dates)
    cols = [f"kr_005930_flow_{w}__{k}d" for w in ("foreign", "inst", "pension") for k in (1, 5, 20)]
    return np.column_stack([np.where(f[c + "__mask"].to_numpy(float) > 0, np.nan, f[c].to_numpy(float)) for c in cols])


def fit_linear(b: Book, kit: S.Kit) -> dict:
    """E0 to E5, their controls and E8, on every horizon."""
    # REQ: RB-SPEC-§8 (raw only, relational only, raw + relational; E5-L leaves one family out)
    d, got = b.d, {}
    kit.bank.x["E-flow"] = flows(d)
    kit.bank.names["E-flow"] = [f"flow_{w}_{k}d" for w in ("foreign", "inst", "pension") for k in (1, 5, 20)]
    controls = {"E1-beta": ("A-beta",), "E1+beta": ("A", "A-beta"), "A-raw": ("A-raw",), "E2-exact": ("B-exact",), "E2-cum": ("B-cum",),
                "E3-shrunk": ("C-shrunk",), "D-raw": ("D-raw",), "E4+raw": ("D", "D-raw"), "E5-raw": ("A-raw", "B-cum", "D-raw"),
                "E8-flow": ("E-flow",), "E8-volume": ("E-volume",)}
    for t, h in b.h.items():
        y, t0 = d.y[t], time.perf_counter()
        sub = S.all_subsets(kit, y, h)
        b.mu[t, "R0"] = b.mu[t, "E0"] = sub[()]
        for f, name in zip(S.FAMILIES, ("E1", "E2", "E3", "E4"), strict=True):
            b.mu[t, name] = sub[(f,)]
            b.mu[t, name + "|only"] = S.linear(kit, y, h, f, own=False)
        for name, fams in controls.items():
            b.mu[t, name] = S.linear(kit, y, h, *fams)
        b.mu[t, "E5-all|only"] = S.linear(kit, y, h, *S.FAMILIES, own=False)
        b.mu[t, "E5"], acc = S.e5(kit, y, h, b.lvl[t], sub)
        b.mu[t, "E5|se0"], acc0 = S.e5(kit, y, h, b.lvl[t], sub, kit.c["e5"]["control_alpha"])
        b.mu[t, "E5-all"] = sub[S.FAMILIES]
        for f in S.FAMILIES:
            b.mu[t, f"E5-all-no{f}"] = sub[tuple(k for k in S.FAMILIES if k != f)]
            b.mu[t, f"E5-no{f}"] = S.by_block(d, lambda v, f=f, acc=acc, sub=sub: sub[tuple(k for k in acc[v] if k != f)])
        got[t] = {"accepted": acc, "accepted_se0": acc0}
        b.seconds[t, "E0-E5"] = time.perf_counter() - t0
        print("linear", t, round(b.seconds[t, "E0-E5"]), flush=True)
    return got


def fit_stages(b: Book, kit: S.Kit, got: dict, gate: dict) -> dict:
    """E5-P, E6 and E7 on the residual of E5 (and of E0 as control)."""
    d, info = b.d, {}
    for t, h in b.h.items():
        y, one = d.y[t][None], t == "CC"
        for base, tag in (("E5", ""), ("E0", "|E0")):
            m, t0 = b.mu[t, base][None], time.perf_counter()
            b.stage(t, "E5-P" + tag, base, S.product_ridge(kit, y, h, m, spread=one), one and not tag)
            b.stage(t, "E7-1" + tag, base, S.structured(kit, y, h, m, spread=one), one and not tag)
            post, mode, log = S.hierarchy(kit, y, h, m)
            b.stage(t, "E7-1-hier" + tag, base, post)
            b.seconds[t, "products" + tag] = time.perf_counter() - t0
            if tag:
                continue
            b.stage(t, "E7-1-mode", base, mode)
            b.stage(t, "E7-0", base, S.structured(kit, y, h, m, isotropic=True))
            b.stage(t, "E7-1-het", base, S.structured(kit, y, h, m, hetero=True, spread=one))
            for kind in ("static", "window"):
                b.stage(t, f"E5-P-{kind}", base, S.product_ridge(kit, y, h, m, kind))
            acc = got[t]["accepted"].__getitem__
            t0 = time.perf_counter()
            b.stage(t, "E6-M", base, S.mains(kit, y, h, m, acc))
            b.stage(t, "E6-M-all", base, S.mains(kit, y, h, m, lambda v: S.FAMILIES))
            if one:
                info["hier"] = log
                b.stage(t, "E6-M-net", base, S.network(kit, y, h, m, "nam", acc))
                if gate["interaction"]["passes"]:  # REQ: RB-SPEC-§11-3
                    b.stage(t, "E6-P", base, S.network(kit, y, h, m, "lowrank"))
                    b.stage(t, "E6-P-gate", base, S.network(kit, y, h, m, "gated"))
            b.seconds[t, "E6"] = time.perf_counter() - t0
        print("stages", t, flush=True)
    t0 = time.perf_counter()
    fits, info["transfer"] = transfer.fit(kit, d.y["CC"], b.mu["CC", "E0"])
    for k, f in fits.items():
        b.stage("CC", k, "E0", f)
    b.seconds["CC", "E7-2"] = time.perf_counter() - t0
    return info


def added(b: Book, t: str, p: str, q: str) -> dict:
    """R2 of p against q on the same days, 95% interval from blocks of 20 days (or h), HAC p value."""
    s = slice(b.d.first_test, None)
    e, f = ((b.d.y[t] - b.mu[t, k])[s] ** 2 for k in (p, q))
    ok = np.isfinite(e) & np.isfinite(f)
    diff, base = (e - f)[ok], f[ok].mean()
    row = {"target": t, "model": p, "against": q, "n": int(ok.sum())}
    if np.allclose(diff, 0, atol=1e-18):
        return row | {"r2_added": 0.0, "lo": 0.0, "hi": 0.0, "p": 1.0}
    lo, hi = block_bootstrap_ci(diff, max(b.d.cfg["adopt"]["block"], b.h[t]))
    return row | {"r2_added": -diff.mean() / base, "lo": -hi / base, "hi": -lo / base, "p": hac_mean_test(diff, h=b.h[t])["p_value"]}


def holm(p: np.ndarray) -> np.ndarray:
    order, out = np.argsort(p), np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return out


def decide(b: Book, gate: dict) -> dict:
    """RB-SPEC §11: each part has to add to the accepted forecast below it, and products need their synthetic gate."""
    fams = pd.DataFrame([added(b, "CC", k, "E0") for k in b.d.cfg["adopt"]["families"]])
    fams["p_holm"] = holm(fams["p"].to_numpy())
    fams["passes"] = (fams["lo"] > 0) & (fams["p_holm"] < 0.05)
    out = {"families": fams.to_dict("records"), "E5": added(b, "CC", "E5", "E0")}
    accepted = "E5" if out["E5"]["lo"] > 0 else "E0"
    later = (("E5-P", "products"), ("E7-1", "bayes"), ("E7-1-hier", "bayes"), ("E6-M", None), ("E7-2", None))
    for name, need in later:
        own = name + "|E0" if accepted == "E0" and ("CC", name + "|E0") in b.mu else name
        q = added(b, "CC", own, "E5" if name == "E6-M" else accepted)
        out[name] = q | {"synthetic": None if need is None else bool(gate[need]["passes"]), "passes": bool(q["lo"] > 0 and (need is None or gate[need]["passes"]))}
    return out | {"accepted_base": accepted, "adopted": [k for k, _ in later if out[k]["passes"]]}


def linear_terms(kit: S.Kit, y: np.ndarray, h: int, fams: tuple, v: int, served: np.ndarray, raw: np.ndarray, lvl: np.ndarray, x: np.ndarray | None = None):
    """(level, lambda x coefficient x input [days, inputs]) of one block of the R0 procedure, from a refit of its last step."""
    d, inp = kit.d, M._Inputs(kit.x(*fams), kit.d.rc["lookback"])
    task = rr.Task("y", h, y)
    fold = SimpleNamespace(fold_id=v, train=range(v - 250), search=range(250), confirm=range(min(250, d.n - v)))
    choice = rr.run_linear(inp, [task], fold, d.rc)[1]["choice"][0]
    seg, z = rr.segment([task], v, d.rc), inp.stage(v).z.double().numpy()
    coef = np.asarray(ln.fit_linear(z[seg.rows[0]], seg.target[0, seg.rows[0]], ln.GRID[choice])) * float(seg.s[0])
    t = np.arange(v, min(v + 250, d.n))
    k = np.abs(raw[t] - lvl[t]).argmax()
    lam = (served[t] - lvl[t])[k] / (raw[t] - lvl[t])[k] if np.abs(raw[t] - lvl[t])[k] > 1e-12 else 0.0
    if x is not None:  # changed inputs under the unchanged scaler: only rows from v on differ
        z = M._Inputs(x, d.rc["lookback"]).stage(v).z.double().numpy()
    return lvl[t], lam * z[t] * coef


def explain(b: Book, kit: S.Kit, got: dict, info: dict) -> dict:
    """Ledger of the 1-day forecast by feature and product, coefficient stability, and the effect of a changed raw input."""
    # REQ: RB-SPEC-§6, SPEC-§9-09
    d, y, rows, coef, gap = b.d, b.d.y["CC"], [], [], 0.0
    lvl, dc = b.lvl["CC"], kit.dict["lag"]
    fit, st, _ = b.st["CC", "E5-P"]
    known = np.isfinite(y - b.mu["CC", "E5"])
    tests, raws = [v for v in d.starts if v >= d.first_test], {}
    chosen = lambda v: fit.coef[v][st.choice[0, d.starts.index(v)], :, 0]  # noqa: E731
    for v in tests:
        fams, t = got["CC"]["accepted"][v], np.arange(v, min(v + 250, d.n))
        if fams not in raws:
            raws[fams] = S.linear(kit, y, 1, *fams, raw=True)
        m, x = linear_terms(kit, y, 1, fams, v, *raws[fams], lvl)
        c = chosen(v)
        z = S.scale_fill(kit.product("lag", v), train_rows(known, v, 1))[t] * c * st.lam[0, d.starts.index(v)]
        gap = max(gap, float(np.abs(m + x.sum(1) + z.sum(1) - b.mu["CC", "E5-P"][t]).max()))
        fam = ["R0"] * 15 + [f for f in fams for _ in kit.bank.names[f]]
        rows += [{"block": v, "part": f, "term": n, "mean_size_bp": float(np.abs(q).mean() * 1e4)} for f, n, q in zip(fam, kit.names(*fams), x.T, strict=True)]
        rows += [{"block": v, "part": "product", "term": n, "mean_size_bp": float(np.abs(q).mean() * 1e4)} for n, q in zip(dc.names, z.T, strict=True)]
        coef.append(c)
    pd.DataFrame(rows).to_csv(OUT / "ledger.csv", index=False)
    c = np.stack(coef)
    live = [(p, q) for p, q in zip(c[:-1], c[1:], strict=True) if p @ p > 0 and q @ q > 0]
    late = [q for q in info["hier"] if q["block"] >= d.first_test]
    post, tau = np.stack([q["mean_positive"] for q in late]), np.stack([q["tau"] for q in late])
    pd.DataFrame({"product": dc.names, "pair": [[*dc.pairs, "missing"][g] for g in dc.group], "mean_coef_bp": c.mean(0) * 1e4, "sd_coef_bp": c.std(0) * 1e4,
                  "positive_blocks": (c > 0).mean(0), "posterior_positive_mean": post.mean(0), "posterior_positive_last": post[-1],
                  "tau_mean": tau.mean(0)[dc.group]}).to_csv(OUT / "products.csv", index=False)
    # one raw value of day v is raised by one point; every feature is computed again; earlier rows must not move
    moves, earlier, fam = [], 0.0, np.array(["R0"] * 15 + [f for f in S.FAMILIES for _ in kit.bank.names[f]])
    raw_all = S.linear(kit, y, 1, *S.FAMILIES, raw=True)
    for v in tests[-5:]:
        tr, c = train_rows(known, v, 1), chosen(v)
        _, x0 = linear_terms(kit, y, 1, S.FAMILIES, v, *raw_all, lvl)
        z0 = S.scale_fill(kit.product("lag", v), tr)[v]
        for s in ("hynix", "nvda", "usd_krw"):
            if not np.isfinite(kit.raw[s][v]):
                continue
            r = kit.raw[s].copy()
            r[v] += 0.01
            new = S.Kit(d, kit.raw | {s: r})
            earlier = max(earlier, max(float(np.nanmax(np.abs(q[:v] - kit.bank.x[f][:v]))) for f, q in new.bank.x.items()))
            _, x1 = linear_terms(kit, y, 1, S.FAMILIES, v, *raw_all, lvl, new.x(*S.FAMILIES))
            z1 = S.scale_fill(new.product("lag", v), tr)[v]
            moves.append({"block": v, "raw_input": s, **{f: float((x1 - x0)[0, fam == f].sum() * 1e4) for f in S.FAMILIES}, "products_before_lambda": float((z1 - z0) @ c * 1e4)})
    pd.DataFrame(moves).to_csv(OUT / "sensitivity_bp.csv", index=False)
    return {"ledger_largest_gap": gap, "changed_input_moves_earlier_rows_by": earlier,
            "product_coef_cosine_next_block": float(np.mean([p @ q / np.sqrt((p @ p) * (q @ q)) for p, q in live])) if live else None,
            "hier_worst_rhat": float(max(q["rhat"] for q in info["hier"])), "hier_mean_accept": float(np.mean([q["accept"] for q in info["hier"]])),
            "products": len(dc.names) - 1}


def equivalence(b: Book, kit: S.Kit) -> float:
    """E7-0: the posterior of the spec under an isotropic prior against the ridge coefficients. Largest relative difference."""
    # REQ: RB-SPEC-§5.1, RB-SPEC-§10.3
    fit, worst, noise = b.st["CC", "E5-P"][0], 0.0, 1.7  # any noise: its ratio to the prior variance is the penalty
    e = b.d.y["CC"] - b.mu["CC", "E5"]
    for v, coef in fit.coef.items():
        rows = train_rows(np.isfinite(e), v, 1)
        z, s = S.scale_fill(kit.product("lag", v), rows)[rows], robust_scale(e[rows])
        for q, ref in zip(fit.settings, coef[:, :, 0], strict=True):
            m, _ = bayes.gaussian_posterior(z, e[rows] / s, np.full(len(rows), noise), np.zeros(z.shape[1]), np.eye(z.shape[1]) * q.alpha * len(rows) / noise)
            worst = max(worst, float(np.abs(m * s - ref).max() / np.abs(ref).max()))
    return worst


def distributions(b: Book) -> pd.DataFrame:
    """Posterior predictive of the product stage (its own assumptions only) beside GARCH-t around the same means."""
    # REQ: RB-SPEC-§5.4
    d, y, rows = b.d, b.d.y["CC"], []
    var, nu, _ = M.garch_variance(d, y, 1)
    late, sc = np.arange(d.n) >= d.first_test, np.sqrt(var * (nu - 2) / nu)
    for name, mu in {"mean": b.lvl["CC"], **{k: b.mu["CC", k] for k in ("E0", "E5", "E5-P", "E7-1", "E7-1-hier")}}.items():
        ok = np.isfinite(y) & late & np.isfinite(mu) & np.isfinite(sc)
        rows.append(R.dist_row(y[ok], cal.Dist("t", mu[ok], sc[ok], nu[ok]), mean=name, spread="garch-t"))
    past = pd.Series(d.series["samsung"]).rolling(b.d.cfg["bayes"]["vol_days"], min_periods=20).std().to_numpy() ** 2
    i = np.arange(d.first_block, d.n)
    for name in ("E5-P", "E7-1", "E7-1-het"):
        fit, st, _ = b.st["CC", name]
        c, lam = (np.repeat(q[0], 250)[: len(i)] for q in (st.choice, st.lam))
        q, noise = np.full(d.n, np.nan), np.full(d.n, np.nan)
        q[i], noise[i] = np.where(c >= 0, fit.var[c, i], np.nan) * lam ** 2, np.where(c >= 0, fit.noise[c, i], np.nan)
        if name.endswith("het"):
            noise = noise * past / pd.Series(past).expanding(250).mean().shift(1).to_numpy()
        ok = np.isfinite(y) & late & np.isfinite(q + noise)
        rows.append(R.dist_row(y[ok], cal.Dist("normal", b.mu["CC", name][ok], np.sqrt(q + noise)[ok], None), mean=name, spread="posterior predictive, normal")
                    | {"coefficient_share_of_variance": float(np.mean(q[ok] / (q + noise)[ok]))})
    return pd.DataFrame(rows)


def feature_manifest(d, kit: S.Kit) -> pd.DataFrame:
    # REQ: RB-SPEC-§3 (sources, windows, coverage of every feature)
    t = pd.DataFrame(kit.bank.lineage)
    x = {(f, n): np.isfinite(q) for f, m in kit.bank.x.items() for n, q in zip(kit.bank.names[f], m.T, strict=True)}
    seen = [x[k] for k in zip(t["family"], t["feature_id"], strict=True)]
    return t.assign(observed_share=[float(q[d.first_test:].mean()) for q in seen], first_date=[str(d.dates[q][0].date()) for q in seen])


def main() -> int:
    t0, d = time.perf_counter(), S.load()
    syn = json.loads((SYN / "manifest.json").read_text(encoding="utf-8"))
    if syn["snapshot_sha256"] != d.sha256 or json.loads(json.dumps(d.cfg)) != syn["config"]:
        raise SystemExit("the synthetic run used another snapshot or config")
    gate, kit, b = syn["gates"], S.Kit(d), Book(d)
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
    got = fit_linear(b, kit)
    info = fit_stages(b, kit, got, gate)
    s = slice(d.first_test, None)
    pd.concat([pd.DataFrame({"target": t, "model": k, "origin": d.dates[s], "y": d.y[t][s], "m": b.lvl[t][s], "mu": mu[s]}) for (t, k), mu in b.mu.items()],
              ignore_index=True).to_parquet(OUT / "artifacts" / "predictions.parquet", index=False)
    pd.DataFrame([{"target": t, "h": b.h[t], "model": k, **R.score(d, d.y[t], mu, b.lvl[t], b.mu[t, "R0"], b.h[t])}
                  for (t, k), mu in b.mu.items() if k != "R0"]).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame([added(b, t, p, q) for t in b.h for p, q in COMPARE if (t, p) in b.mu and (t, q) in b.mu]).to_csv(OUT / "pairs.csv", index=False)
    pd.concat([S.table(d, st, f, target=t, model=k, base=base) for (t, k), (f, st, base) in b.st.items()]).to_csv(OUT / "choices.csv", index=False)
    pd.DataFrame([{"target": t, "block": v, "accepted": "".join(q["accepted"][v]), "accepted_se0": "".join(q["accepted_se0"][v])}
                  for t, q in got.items() for v in d.starts if v >= d.first_test]).to_csv(OUT / "families.csv", index=False)
    feature_manifest(d, kit).to_csv(OUT / "features.csv", index=False)
    econ, curves = R.money(b, [("CC", k) for k in SHOWN if ("CC", k) in b.mu])
    econ.to_csv(OUT / "economics.csv", index=False)
    curves.to_parquet(OUT / "artifacts" / "equity.parquet")
    distributions(b).to_csv(OUT / "distributions.csv", index=False)
    decision, checks = decide(b, gate), explain(b, kit, got, info)
    checks["isotropic_posterior_vs_ridge"] = equivalence(b, kit)
    tr = info["transfer"]
    base = tr["daily"]["base"].mean()
    lo, hi = block_bootstrap_ci((tr["daily"]["pooled"] - tr["daily"]["base"]).dropna().to_numpy(), 20)
    mf.write_json(OUT / "manifest.json", {
        "written_at": mf.utc_now(), "config": d.cfg, "config_sha256": mf.sha256_lf(S.CONFIG), "snapshot": d.cfg["snapshot"], "snapshot_sha256": d.sha256,
        "seed": d.cfg["seed"], "first_origin": str(d.dates[d.first_test].date()), "last_origin": str(d.dates[-1].date()), "decision": decision, "gates": gate,
        "interaction_networks": "fitted" if ("CC", "E6-P") in b.mu else "not fitted: the synthetic gate of H4 / H5 did not hold (RB-SPEC §11-3)",
        "checks": checks, "shrink_omega": kit.bank.omega,
        "transfer": {k: tr[k] for k in ("stocks", "products", "members_r2_added_by_pooled")} | {"members_lo": -hi / base, "members_hi": -lo / base},
        "artifacts_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((OUT / "artifacts").glob("*.parquet"))},
        "code_sha256": {f.as_posix(): mf.sha256_lf(f) for f in sorted(Path("src/tchin/rb").glob("*.py"))},
        "resources": {"seconds_total": time.perf_counter() - t0, "peak_memory_mb": R.peak_memory_mb(), "seconds": {f"{t}/{k}": v for (t, k), v in b.seconds.items()}},
        "scope": "development windows only; the locked period P is not used", "environment": mf.environment(), **mf.git_info()})
    print(json.dumps(decision, indent=1, default=str), checks, round(time.perf_counter() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
