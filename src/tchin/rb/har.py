"""HAR on high-low variances, shared by 50 stocks, as the size beside a separate mean forecast of Samsung.

    python -m src.tchin.rb.har

log f = b0 + b1 log HL(1) + b5 log HL(5) + b22 log HL(22). Rows, loss, clipping, penalties and limits are those of ``panel_volatility``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize_scalar
from scipy.stats import t as student

from src.tchin.evaluation import calibration as cal
from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.rb import panel_volatility as V
from src.tchin.rb import stages as S
from src.tchin.rb.bank import shift
from src.tchin.stdf import panel as P
from src.tchin.stdf.report import dist_row
from src.tchin.train import manifest as mf

CONFIG, OUT = Path("configs/ra_har.yaml"), Path("experiments/ra_har")
CENTERS = {"R0": (Path("experiments/ra_tchin_g22_now/predictions.parquet"), "R0"), "R1-sparse 13": (Path("experiments/ra_tchin_g13/predictions.parquet"), "R1-sparse")}
WINDOWS = (1, 5, 22)


def freedom(x: np.ndarray) -> float:
    """Degrees of freedom of a Student-t with variance one, by maximum likelihood."""
    x = x[np.isfinite(x)]
    f = lambda nu: -student.logpdf(x * np.sqrt(nu / (nu - 2)), nu).mean() - 0.5 * np.log(nu / (nu - 2))  # noqa: E731
    return float(minimize_scalar(f, bounds=(2.05, 60), method="bounded").x)


def har(c: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Forecasts for Samsung and the coefficients of every window."""
    d = S.load()
    step, p = d.cfg["grid"]["step"], P.load(d, c["panel"]["size"])
    member, y1 = p.rank <= c["panel"]["size"], p.y["CC"]
    r = np.stack([shift(q, 1) for q in y1])
    seen = np.isfinite(r)
    hl = np.stack([V.high_low(pd.read_parquet(Path(d.cfg["panel"]["raw"]) / f"{s}.parquet"), d.dates) for s in p.symbols])
    x = np.stack([np.log(V.roll(hl, w) + V.FLOOR) for w in WINDOWS], -1)      # [A, n, 3]
    order, days, out, log = seen.cumsum(1), np.arange(d.n), [], []
    for v in [d.first_test + step * w for w in range(c["windows"])]:
        end = min(v + step, d.n)
        use = np.array([seen[i, :v].sum() >= c["panel"]["min_days"] and member[i, v:end].any() for i in range(len(r))])
        past = pd.Series(r[0, :v][seen[0, :v]] ** 2).rolling(22).mean().dropna()
        lo, hi = np.log(max(past.min(), V.FLOOR) * c["limits"][0]), np.log(past.max() * c["limits"][1])
        for h in c["horizons"]:
            y = V.ahead(y1 ** 2, h)
            ok = np.isfinite(y) & seen & member & use[:, None] & (order > 250)
            i, t = np.nonzero(ok & (days + h < v))
            inner = t >= v - c["fit"]["inner_days"]
            first = np.flatnonzero(t + h < v - c["fit"]["inner_days"])
            raw, yy, zero = x[i, t], y[i, t], np.zeros(len(i))

            def scaled(rows, at, raw=raw):
                q, clip = raw[rows], np.nanquantile(raw[rows], c["fit"]["clip"], axis=0)
                m, sd = np.nanmean(np.clip(q, *clip), 0), np.nanstd(np.clip(q, *clip), 0)
                return np.column_stack([np.ones(len(at)), np.nan_to_num((np.clip(at, *clip) - m) / sd)])

            z = scaled(first, raw)
            score = lambda a: V.qlike(yy[inner], z[inner] @ V.fit(z[first], zero[first], yy[first], a)[0]).mean()  # noqa: E731, B023
            pen = min(c["fit"]["penalties"], key=score)
            every = np.arange(len(i))
            b, _ = V.fit(scaled(every, raw), zero, yy, pen)
            own = np.flatnonzero(seen[0] & (order[0] > 250) & (days < end))
            f = np.clip(scaled(every, x[0, own]) @ b, lo, hi)
            told = (own + h < v) & np.isfinite(V.ahead(y1[0], h, np.sum)[own])
            nu = freedom(V.ahead(y1[0], h, np.sum)[own][told] / np.sqrt(h * np.exp(f[told])))
            te = own >= v
            out.append(pd.DataFrame({"h": h, "day": own[te], "HAR": f[te], "nu_har": nu}))
            log.append({"window": v, "h": h, "stocks": int(use.sum()), "train": len(i), "penalty": pen, "nu": nu, **dict(zip(["b0", *(f"b{w}" for w in WINDOWS)], b, strict=True))})
    return pd.concat(out, ignore_index=True), pd.DataFrame(log), d.dates


def spread(logf: np.ndarray, nu: np.ndarray, h: int) -> np.ndarray:
    return np.sqrt(h * np.exp(logf) * (nu - 2) / nu)


def point_nll(y: np.ndarray, d: cal.Dist) -> np.ndarray:
    return -student.logpdf((y - d.loc) / d.scale, d.df) + np.log(d.scale)


def compare(t: pd.DataFrame, block: int) -> tuple[pd.DataFrame, dict]:
    """Both sizes around every center on the same days. t: h, day, y, the centers, GARCH-t, nu, HAR, nu_har."""
    rows, gain = [], {}
    for h, q in t.groupby("h"):
        for center in CENTERS:
            q1 = q[np.isfinite(q[center])]
            y, mu = q1["y"].to_numpy(), q1[center].to_numpy()
            both = {"GARCH-t": cal.Dist("t", mu, spread(q1["GARCH-t"].to_numpy(), q1["nu"].to_numpy(), h), q1["nu"].to_numpy()),
                    "HAR": cal.Dist("t", mu, spread(q1["HAR"].to_numpy(), q1["nu_har"].to_numpy(), h), q1["nu_har"].to_numpy())}
            rows += [dist_row(y, f, h=h, center=center, size=k) | {"qlike": float(V.qlike(q1["v"].to_numpy(), q1[k].to_numpy()).mean())} for k, f in both.items()]
            x = point_nll(y, both["GARCH-t"]) - point_nll(y, both["HAR"])
            gain[f"{center}, {h}d"] = {"nll_gain": float(x.mean()), **{f"ci95_block{b}": block_bootstrap_ci(x, max(b, h)) for b in (block, 40, 60)}}
    return pd.DataFrame(rows), gain


def decide(rows: pd.DataFrame, gain: dict, new: pd.DataFrame, old: pd.DataFrame, g: dict) -> dict:
    a, b = (q.set_index("model").loc["R1-sparse"] for q in (new, old))
    c = rows[(rows["h"] == 1) & (rows["center"] == "R0") & (rows["size"] == "HAR")].iloc[0]
    lo, k = gain["R0, 1d"][f"ci95_block{g['C_size']['block_days']}"][0], g["C_size"]["coverage80"]
    return {"A_fewer_groups": {"score_13": float(a["score"]), "score_22": float(b["score"]), "passed": bool(a["score"] - b["score"] <= g["A_fewer_groups"]["score_new_minus_old_at_most"])},
            "B_replaces_R0": {"score_13": float(a["score"]), "score_R0": float(new.set_index("model").loc["R0", "score"]), "better_windows": int(a["better_folds"]), "passed": str(a["accepted"]) == "True"},
            "C_size": {"nll_gain": gain["R0, 1d"]["nll_gain"], "lower_end": lo, "coverage80": float(c["cover_0.8"]), "passed": bool(lo > 0 and k[0] <= c["cover_0.8"] <= k[1])}}


def main() -> int:
    c, pv = (yaml.safe_load(p.read_text(encoding="utf-8")) for p in (CONFIG, V.CONFIG))
    OUT.mkdir(parents=True, exist_ok=True)
    f, log, dates = har(pv)
    t = pd.read_parquet(V.OUT / "artifacts" / "forecasts.parquet")
    t = t[t["symbol"] == "005930"].rename(columns={"y": "v", "total": "y"})[["h", "day", "y", "v", "GARCH-t", "nu"]].merge(f, on=["h", "day"], how="left", validate="1:1")
    if t["HAR"].isna().any():
        raise ValueError("HAR misses days")
    t["origin"] = dates[t["day"]]
    for name, (path, model) in CENTERS.items():
        q = pd.read_parquet(path)
        q = q[q["model_id"] == model].rename(columns={"horizon": "h", "mu_calibrated": name})[["origin", "h", name]]
        t = t.merge(q, on=["origin", "h"], how="left", validate="1:1")
    rows, gain = compare(t, c["gates"]["C_size"]["block_days"])
    new, old = (pd.read_csv(Path("experiments") / k / "decision.csv") for k in ("ra_tchin_g13", "ra_tchin_g22_now"))
    got = decide(rows, gain, new, old, c["gates"])
    (OUT / "artifacts").mkdir(exist_ok=True)
    t.to_parquet(OUT / "artifacts" / "forecasts.parquet")
    rows.to_csv(OUT / "distributions.csv", index=False)
    log.to_csv(OUT / "har_fits.csv", index=False)
    mf.write_json(OUT / "manifest.json", {"written_at": mf.utc_now(), "config": c, "config_sha256": mf.sha256_lf(CONFIG), "decision": got, "gains": gain, "scope": "development days only; the locked period P is not used",
                                          "environment": mf.environment(), **mf.git_info()})
    print(json.dumps({"decision": got, "gains": gain}, indent=1))
    print(rows.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
