"""Phase 1 reporting only. Run python -m experiments.neural_fd_gl_chin.phase1."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.gl.run_derived import bounds
from src.tchin.gl.run_fd_gl import Setup
from src.tchin.neural.config import BASE, OUT
from src.tchin.neural.dataset import split
from src.tchin.neural.evaluation import aligned

RUN = "e59af0f9ed89d97c"
MODELS = ["N0-B", "N1", "N2", "N3-A", "N3-B", "MLP"]
ROOT = OUT / "real" / RUN
DEST = Path(__file__).parent / "phase1"


def collect(s):
    u = s.u
    assert str(u.d.dates[-1].date()) == "2024-12-18" and u.hs[0] == 1
    assert not (u.member & u.samsung).any()
    at = np.flatnonzero((u.member | u.samsung) & (u.day >= bounds(u, 0)[0]))
    forecasts = {"mean": np.zeros(len(at))}
    with np.load(BASE) as a:
        for name, key in (("R0", "M0"), ("M3", "M3")):
            forecasts[name] = aligned(a["at"], a[f"{key}/A/1"], at)
    log = []
    for model in MODELS:
        rows, pred = [], []
        for k in range(17):
            start, end = bounds(u, k)
            with np.load(ROOT / f"{model}_1_{k}.npz") as data:
                ix = data["at"]
                assert np.array_equal(ix, at[(u.day[at] >= start) & (u.day[at] < end)])
                rows.append(ix)
                pred.append(data["forecast"])
                meta = json.loads(str(data["metadata"]))
                log.append(dict(model=model, window=k, **meta))
        forecasts[model] = aligned(np.concatenate(rows), np.concatenate(pred), at)
    for k in range(17):
        start, end = bounds(u, k)
        parts = split(u, start, end, 1, s.zu[:, 0])
        assert u.day[parts["fit"]].max() + 1 < start - u.base["window"]["search"]
        for p in ("search", "refit"):
            assert u.day[parts[p]].max() + 1 < start
        assert not u.samsung[parts["refit"]].any()
    return at, forecasts, pd.DataFrame(log)


def main():
    s = Setup(torch.device("cpu"))
    u = s.u
    at, forecasts, log = collect(s)
    report = ROOT / "reports" / ("_".join(MODELS) + "_1")
    scores = pd.read_csv(report / "scores.csv")
    comparisons = pd.read_csv(report / "comparisons.csv")
    windows, contrasts = [], []
    for group, mask, y, scale in (
        ("99", u.member, u.z[:, 0], np.ones(len(u.day))),
        ("Samsung", u.samsung, s.y[:, 0] - s.mean[:, 0], s.unit[:, 0]),
    ):
        keep = mask[at] & np.isfinite(y[at])
        r = at[keep]
        error = pd.DataFrame(
            {m: (y[r] - scale[r] * f[keep]) ** 2 for m, f in forecasts.items()}, index=u.day[r]
        )
        assert np.isfinite(error.values).all()
        daily = error.groupby(level=0).mean()
        expected = scores[(scores.group == group) & (scores.part == "all")].set_index("model")
        for m in forecasts:
            np.testing.assert_allclose(daily[m].mean(), expected.loc[m, "mse"], rtol=1e-9)
        for k in range(17):
            start, end = bounds(u, k)
            section = daily.loc[start : end - 1]
            windows.append(
                dict(
                    group=group,
                    window=k,
                    start=u.d.dates[section.index.min()].date(),
                    end=u.d.dates[section.index.max()].date(),
                    days=len(section),
                    **(1 - section.mean() / section["mean"].mean()).to_dict(),
                )
            )
        for model, ref in [("N3-B", "N3-A"), ("N3-B", "N2"), ("N3-B", "MLP"), ("N3-A", "N1")]:
            delta = ((daily[ref] - daily[model]) / daily["mean"].mean()).to_numpy()
            lo, hi = block_bootstrap_ci(delta, 20, n_boot=5000)
            contrasts.append(
                dict(group=group, model=model, against=ref, gain=delta.mean(), lo=lo, hi=hi)
            )
    synthetic = pd.read_csv(OUT / "synthetic" / RUN / "synthetic.csv")
    runtime = pd.read_json(ROOT / "runtime.jsonl", lines=True)
    assert len(synthetic) == 40 and len(runtime) == 6 and len(comparisons) == 36
    DEST.mkdir(exist_ok=True)
    for name, df in dict(
        synthetic=synthetic,
        scores=scores,
        comparisons=comparisons,
        by_window=pd.DataFrame(windows),
        diagnostics=pd.DataFrame(contrasts),
        settings=log,
        runtime=runtime,
    ).items():
        df.to_csv(DEST / f"{name}.csv", index=False)
    print("Verified 102 forecasts, 17 time splits and aggregate losses.")


if __name__ == "__main__":
    main()
