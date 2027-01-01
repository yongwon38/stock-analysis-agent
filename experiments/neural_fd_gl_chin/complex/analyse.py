"""Scores, width correction, intervals and the verdicts of configs/neural_fd_gl_chin_complex.yaml."""

import numpy as np
import pandas as pd

from ..training import analyse as an
from .run import OUT, D, K, R, save

NEW = R["order"]
WIDE = ["N3-B", *NEW]
ALL = ["R0", "M3", "N2", "N2~", *WIDE, *[m + "~" for m in WIDE]]


def contrasts():
    pairs = [(m + s, ref) for s in ("", "~") for m in NEW for ref in ("N3-B" + s, "M3", "R0")]
    pairs += [(a + s, b + s) for s in ("", "~") for a, b in (("N5", "N4"), ("N6", "N5"))]
    assert len(set(pairs)) == R["inference"]["family"]
    return pairs


def load():
    with np.load(D.parent / "diagnosis/inputs.npz", allow_pickle=False) as f:
        keys = ["dates", "day", "win", "sam", "symbol", "unit", "z", "raw", "M3", "R0", "N2", "N3-B"]
        a = {k: f[k] for k in keys}
    assert a["dates"].max() == np.datetime64(R["cutoff"])
    for m in NEW:
        a[m] = np.empty(len(a["day"]))
        for k in K:
            ix = a["win"] == k
            with np.load(OUT / f"{m}_replay_{k}.npz") as b, np.load(an.ex.ROOT / f"N3-B_1_{k}.npz") as old:
                np.testing.assert_array_equal(b["at"], old["at"])
                np.testing.assert_array_equal(a["N3-B"][ix], old["forecast"])
                a[m][ix] = b["forecast"]
        assert np.isfinite(a[m]).all()
    return a


def calibrate(a, models):
    """Adds model~ : each window times the factor of the ended forecasts before it."""
    rows = []
    for m in models:
        a[m + "~"] = np.empty(len(a["day"]))
        for k in K:
            cur = a["win"] == k
            start = a["day"][cur].min()
            ok = ~a["sam"] & np.isfinite(a["z"]) & (a["day"] + 1 < start) & (a["win"] < k)
            d = a["day"][ok]
            alpha = an.coefficient(a["z"][ok], a[m][ok], 1.0 / np.bincount(d)[d]) if len(d) else 1.0
            a[m + "~"][cur] = alpha * a[m][cur]
            rows.append(dict(model=m, window=k, alpha=alpha, rows=len(d)))
    return rows


def evaluate(a, group):
    sam = group == "Samsung"
    y = a["raw" if sam else "z"]
    ok = (a["sam"] == sam) & np.isfinite(y)
    d, win, y = a["day"][ok], a["win"][ok], y[ok]
    unit = a["unit"][ok] if sam else 1.0
    days, at = np.unique(d, return_inverse=True)
    n = np.bincount(at)
    loss = np.column_stack([np.bincount(at, (y - p) ** 2) / n for p in [0 * y, *(a[m][ok] * unit for m in ALL)]])
    w = np.array([win[d == x][0] for x in days]) if sam else pd.Series(win).groupby(at).first().to_numpy()
    parts = dict(all=w >= 0, first8=w < 8, last9=w >= 8, without0=w > 0, **{f"w{k:02}": w == k for k in K})
    scores = []
    for part, mask in parts.items():
        s = loss[mask].sum(0)
        scores += [dict(group=group, part=part, model=m, r2=100 * (1 - s[i] / s[0]), days=int(mask.sum())) for i, m in enumerate(ALL, 1)]
    c, rows = R["inference"], []
    for b in c["blocks"]:
        sims = an.resample(loss, b)
        for m, ref in contrasts():
            i, j = ALL.index(m), ALL.index(ref)
            q = c["alpha"] / 2
            lo, hi, alo, ahi = np.quantile(sims[:, i] - sims[:, j], [q, 1 - q, q / c["family"], 1 - q / c["family"]])
            gain = scores[i]["r2"] - scores[j]["r2"]
            rows.append(dict(group=group, model=m, ref=ref, block=b, gain=gain, lo=lo, hi=hi, adjlo=alo, adjhi=ahi))
    return scores, rows, int(ok.sum())


def decide(scores, ci):
    s = scores.set_index(["group", "part", "model"]).r2
    t = R["thresholds"]

    def gain(g, m, ref):
        return [s[(g, p, m)] - s[(g, p, ref)] for p in ("all", "first8", "last9")]

    def certain(g, m, ref):
        return bool((ci[(ci.group == g) & (ci.model == m) & (ci.ref == ref)].adjlo > 0).all())

    rows = []
    for form in ("~", ""):
        for m in NEW:
            for rule, g, ref in [("structure_helps", "99", "N3-B" + form), ("beats_M3", "99", "M3"), ("beats_R0_samsung", "Samsung", "R0")]:
                x = gain(g, m + form, ref)
                ok = x[0] >= t["all"] and x[2] >= t["last9"] if rule == "structure_helps" else min(x) > 0
                rows.append(dict(rule=rule, model=m + form, ref=ref, all=x[0], first8=x[1], last9=x[2], passed=bool(ok), certain=certain(g, m + form, ref)))
        for m, ref in (("N5", "N4"), ("N6", "N5")):
            x = gain("99", m + form, ref + form)
            ok = x[0] >= t["all"] and x[2] >= t["last9"]
            rows.append(dict(rule="step_helps", model=m + form, ref=ref + form, all=x[0], first8=x[1], last9=x[2], passed=bool(ok), certain=certain("99", m + form, ref + form)))
    return pd.DataFrame(rows).assign(judged=lambda q: q.model.str.endswith("~"))


def main():
    a = load()
    save("coefficients", calibrate(a, ["N2", *WIDE]))
    out = [evaluate(a, g) for g in ("99", "Samsung")]
    scores = pd.DataFrame(out[0][0] + out[1][0])
    ci = pd.DataFrame(out[0][1] + out[1][1])
    old = pd.read_csv(D.parent / "training/scores.csv", dtype={"group": str})[["group", "part", "model", "r2"]]
    both = scores.merge(old, on=["group", "part", "model"], suffixes=("", "_old"))
    assert len(both) == 2 * 21 * 6, len(both)  # R0, M3, N2, N3-B, N2~, N3-B~ as published before
    np.testing.assert_allclose(both.r2, both.r2_old, atol=1e-8, rtol=0)
    save("scores", scores)
    save("intervals", ci)
    verdict = decide(scores, ci)
    save("decisions", verdict)
    print("rows", out[0][2], out[1][2])
    print(scores[~scores.part.str.startswith("w0") & ~scores.part.str.startswith("w1")].pivot_table(index="model", columns=["group", "part"], values="r2", sort=False).round(4).to_string())
    print(verdict.round(4).to_string())


if __name__ == "__main__":
    main()
