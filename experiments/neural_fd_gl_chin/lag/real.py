"""Train on the real 1-day labels, 17 windows, with the confirmed penalties; then score. Rules: configs/neural_lag_chin.yaml."""

import time
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.tchin.neural.dataset import split

from ..complex import analyse as cx
from ..training import run as tr
from .model import OUT, D, R, RowsPanel, fit

NAME = "LAG"
ALL = ["R0", "M3", "N3-B", "N6", NAME, "N3-B~", "N6~", NAME + "~"]


def contrasts():
    return [(NAME + s, ref) for s in ("", "~") for ref in ("N3-B" + s, "N6" + s, "M3", "R0")]


def train():
    chosen = pd.read_csv(D / "chosen.csv").iloc[0]
    assert bool(chosen.passed), "the made-up test did not pass"
    tr.save = lambda *a, **k: None
    u, rows = tr.bounded_load(), []
    for k in range(17):
        path = OUT / f"{NAME}_{k}.npz"
        start, end = tr.ex.rd.bounds(u, k)
        parts = split(u, start, end, 1, u.zu)
        for part in ("fit", "search", "refit"):
            assert not u.samsung[parts[part]].any() and u.day[parts[part]].max() + 1 < start - (250 if part == "fit" else 0)
        if not path.exists():
            t = time.perf_counter()
            near = np.flatnonzero(u.day < end)
            p = RowsPanel(u.x[1][np.ix_(near, u.cols)], u.zu[near], u.stock[near], u.day[near], tr.ex.DEVICE)
            path.with_suffix(".pt").unlink(missing_ok=True)
            f, info = fit(p, {a: np.searchsorted(near, v) for a, v in parts.items()}, path.with_suffix(".pt"), float(chosen.l_main), float(chosen.l_product))
            np.savez_compressed(path, at=parts["test"], forecast=f, seconds=time.perf_counter() - t, **info)
        with np.load(path) as a:
            np.testing.assert_array_equal(a["at"], u.at[u.win == k])
            rows.append(dict(window=k, refit=len(parts["refit"]), best_epoch=int(a["best_epoch"]), validation_mse=float(a["validation_mse"]), seconds=float(a["seconds"])))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(D / "settings.csv", index=False, float_format="%.10g")


def decide(scores, ci):
    s, t, rows = scores.set_index(["group", "part", "model"]).r2, R["real"]["thresholds"], []
    for form in ("~", ""):
        m = NAME + form
        for rule, g, ref in [("structure_helps", "99", "N3-B" + form), ("beats_M3", "99", "M3"), ("beats_R0_samsung", "Samsung", "R0")]:
            x = [s[(g, p, m)] - s[(g, p, ref)] for p in ("all", "first8", "last9")]
            ok = x[0] >= t["all"] and x[2] >= t["last9"] if rule == "structure_helps" else min(x) > 0
            sure = bool((ci[(ci.group == g) & (ci.model == m) & (ci.ref == ref)].adjlo > 0).all())
            rows.append(dict(rule=rule, model=m, ref=ref, all=x[0], first8=x[1], last9=x[2], passed=bool(ok), certain=sure, judged=form == "~"))
    return pd.DataFrame(rows)


def score():
    a = cx.load()
    a[NAME] = np.empty(len(a["day"]))
    for k in range(17):
        with np.load(OUT / f"{NAME}_{k}.npz") as b:
            a[NAME][a["win"] == k] = b["forecast"]
    assert np.isfinite(a[NAME]).all()
    pd.DataFrame(cx.calibrate(a, ["N3-B", "N6", NAME])).to_csv(D / "coefficients.csv", index=False, float_format="%.10g")
    with patch.multiple(cx, ALL=ALL, contrasts=contrasts, R={**cx.R, "inference": R["real"]["inference"]}):
        out = [cx.evaluate(a, g) for g in ("99", "Samsung")]
    scores, ci = pd.DataFrame(out[0][0] + out[1][0]), pd.DataFrame(out[0][1] + out[1][1])
    old = pd.read_csv(D.parent / "complex/scores.csv", dtype={"group": str})
    both = scores.merge(old, on=["group", "part", "model"], suffixes=("", "_old"))
    assert len(both) == 2 * 21 * 6
    np.testing.assert_allclose(both.r2, both.r2_old, atol=1e-8, rtol=0)
    verdict = decide(scores, ci)
    for name, q in (("scores", scores), ("intervals", ci), ("decisions", verdict)):
        q.to_csv(D / (name + ".csv"), index=False, float_format="%.14g")
    print(scores[scores.part.isin(["all", "first8", "last9", "without0"])].pivot_table(index="model", columns=["group", "part"], values="r2", sort=False).round(4).to_string())
    print(verdict.round(4).to_string())
    print(ci.round(3).to_string())


if __name__ == "__main__":
    train()
    score()
