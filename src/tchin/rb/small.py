"""Hierarchical Bayesian products on seven fixed products, on the residual of R0 (follow-up of rb/evaluate.py).

    python -m src.tchin.rb.small

Synthetic labels are those of rb/synthetic.py. Development windows only; taxes and dividends are not included.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tchin.rb import stages as S
from src.tchin.rb.evaluate import Book, added
from src.tchin.rb.pairs import Dictionary
from src.tchin.rb.synthetic import noises, old_labels, signals
from src.tchin.stdf import models as M
from src.tchin.stdf import report as R
from src.tchin.stdf.synthetic import score
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/rb_small.yaml"), Path("experiments/rb_small")
EARLIER = Path("experiments/rb_hr_chin/artifacts/predictions.parquet")


def dictionary(prim: dict, products: list) -> Dictionary:
    """Every product is its own group, so each one has its own shrinkage scale and nothing is smoothed."""
    # REQ: RB-SPEC-§5.2
    return Dictionary(prim, {"lag": [], "lag_a": [0], "lag_b": [0], "bins_a": [[0, 0]], "bins_b": [[0, 0]], "window": products})


def synthetic(kit: S.Kit) -> pd.DataFrame:
    # REQ: RB-SPEC-§7
    d, c, rows = kit.d, kit.c["synthetic"], []
    sig, noise = signals(kit), noises(d, np.random.default_rng(d.cfg["seed"]))
    live = np.isfinite(d.y["CC"])
    keys = [("null", 0.0, q) for q in noise] + [(k, r, "normal") for r in c["rho"] for k in sig]
    s = np.stack([np.sqrt(r) * sig[k] if r else np.zeros(d.n) for k, r, _ in keys])
    y = np.stack([np.where(live, a + np.sqrt(1 - r) * noise[q], np.nan) for a, (_, r, q) in zip(s, keys, strict=True)])
    y2, s2, k2 = old_labels(kit)
    for labels, truth, names in ((y, s, keys), (y2, np.nan_to_num(s2), k2)):
        lvl = np.stack([M.level(d, q, 1) for q in labels])
        base = np.stack([S.linear(kit, q, 1) for q in labels])
        post, mode, _ = S.hierarchy(kit, labels, 1, base, "small")
        for name, fit in {"small-ridge": S.product_ridge(kit, labels, 1, base, "small"), "small-hier": post, "small-mode": mode}.items():
            st = S.finish(d, name, labels, 1, base, lvl, fit)
            for i, k in enumerate(names):
                rows += score(d, labels[i], st.served[i], lvl[i], truth[i], name, *k, float((st.lam[i, -17:] > 0).mean()))
    return pd.DataFrame(rows)


def main() -> int:
    t0, own, d = time.perf_counter(), yaml.safe_load(CONFIG.read_text(encoding="utf-8")), S.load()
    kit = S.Kit(d)
    kit.dict["small"] = dictionary(kit.bank.prim, own["products"])
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
    syn = synthetic(kit)
    syn.to_csv(OUT / "synthetic.csv", index=False)
    print("synthetic", round(time.perf_counter() - t0), flush=True)
    b, logs = Book(d), {}
    old = pd.read_parquet(EARLIER)
    old = old[old["model"].isin(["E0", "E7-1-hier|E0"])]
    for t, h in b.h.items():
        y = d.y[t]
        b.mu[t, "R0"] = S.linear(kit, y, h)
        q = {k: g.set_index("origin")["mu"].reindex(d.dates).to_numpy() for k, g in old[old["target"] == t].groupby("model")}
        at = slice(d.first_test, None)
        if not np.allclose(q["E0"][at], b.mu[t, "R0"][at], equal_nan=True, atol=1e-10):
            raise SystemExit("R0 differs from the earlier run")
        b.mu[t, "hier-60"] = q["E7-1-hier|E0"]
        m = b.mu[t, "R0"][None]
        post, mode, logs[t] = S.hierarchy(kit, y[None], h, m, "small")
        for name, fit in {"small-hier": post, "small-mode": mode, "small-ridge": S.product_ridge(kit, y[None], h, m, "small")}.items():
            b.stage(t, name, "R0", fit)
    s = slice(d.first_test, None)
    pd.DataFrame([{"target": t, "model": k, **R.score(d, d.y[t], mu, b.lvl[t], b.mu[t, "R0"], b.h[t])} for (t, k), mu in b.mu.items()]).to_csv(OUT / "results.csv", index=False)
    pairs = pd.DataFrame([added(b, t, p, q) for t in b.h for p, q in (("small-hier", "R0"), ("small-hier", "small-ridge"), ("small-hier", "hier-60"), ("small-ridge", "R0"))])
    pairs.to_csv(OUT / "pairs.csv", index=False)
    pd.concat([S.table(d, st, f, target=t, model=k) for (t, k), (f, st, _) in b.st.items()]).to_csv(OUT / "choices.csv", index=False)
    econ, _ = R.money(b, [("CC", k) for k in ("R0", "small-hier", "small-ridge", "hier-60")])
    econ.to_csv(OUT / "economics.csv", index=False)
    late = [q for q in logs["CC"] if q["block"] >= d.first_test]
    coef = np.stack([b.st["CC", "small-hier"][0].coef[q["block"]][0, :, 0] for q in late])
    pd.DataFrame({"product": kit.dict["small"].names, "mean_coef_bp": coef.mean(0) * 1e4, "positive_blocks": (coef > 0).mean(0),
                  "tau": np.mean([q["tau"] for q in late], 0)}).to_csv(OUT / "products.csv", index=False)
    pd.concat([pd.DataFrame({"target": t, "model": k, "origin": d.dates[s], "y": d.y[t][s], "m": b.lvl[t][s], "mu": mu[s]}) for (t, k), mu in b.mu.items()],
              ignore_index=True).to_parquet(OUT / "artifacts" / "predictions.parquet", index=False)
    first = pairs.iloc[0].to_dict()
    mf.write_json(OUT / "manifest.json", {
        "written_at": mf.utc_now(), "config": own, "config_sha256": mf.sha256_lf(CONFIG), "base_config_sha256": mf.sha256_lf(S.CONFIG), "snapshot_sha256": d.sha256,
        "seed": d.cfg["seed"], "decision": first | {"adopted": bool(first["lo"] > 0)}, "worst_rhat": float(max(q["rhat"] for v in logs.values() for q in v)),
        "code_sha256": {f.as_posix(): mf.sha256_lf(f) for f in sorted(Path("src/tchin/rb").glob("*.py"))}, "seconds": time.perf_counter() - t0,
        "scope": "development windows only; the locked period P is not used", "environment": mf.environment(), **mf.git_info()})
    print(json.dumps(first), round(time.perf_counter() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
