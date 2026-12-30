import numpy as np
import pandas as pd

from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.gl.fd_gl import shrink

from .config import BASE, MODELS


def combine(s, j, at, residual, previous, start):
    """Use completed earlier forecasts only, shrink in original return units."""
    gamma = 0.0
    if previous:
        rows, f = map(np.concatenate, zip(*previous, strict=True))
        ok = s.u.member[rows] & (s.u.day[rows] + s.u.hs[j] < start)
        past = rows[ok]
        gamma = shrink(s.y[past, j] - s.r0[past, j], s.unit[past, j] * f[ok])
    baseline = (s.r0[at, j] - s.mean[at, j]) / s.unit[at, j]
    return baseline + gamma * residual, gamma


def aligned(rows, values, target):
    order = rows.argsort()
    if not np.array_equal(rows[order], np.sort(target)) or len(np.unique(rows)) != len(rows):
        raise ValueError("Forecast row mismatch")
    return values[order[np.searchsorted(rows[order], target)]]


def evaluate(s, c, root, models, horizons):
    u = s.u
    first = u.base["window"]["first_test"]
    at = np.flatnonzero((u.member | u.samsung) & (u.day >= first))
    scores, comparisons = [], []
    with np.load(BASE) as base:
        for h in horizons:
            j = u.hs.index(h)
            forecasts = {"mean": np.zeros(len(at))}
            for name, key in (("R0", "M0"), ("M3", "M3")):
                forecasts[name] = aligned(base["at"], base[f"{key}/A/{h}"], at)
            for name in models:
                if name == "N0":
                    continue
                rows, values = [], []
                for k in range(17):
                    with np.load(root / f"{name}_{h}_{k}.npz") as a:
                        rows.append(a["at"])
                        values.append(a["forecast"])
                forecasts[name] = aligned(np.concatenate(rows), np.concatenate(values), at)
            for group, mask, truth, units in (
                ("99", u.member, u.z[:, j], np.ones(len(u.day))),
                ("Samsung", u.samsung, s.y[:, j] - s.mean[:, j], s.unit[:, j]),
            ):
                ok = mask[at] & np.isfinite(truth[at])
                r = at[ok]
                losses = {}
                for name, f in forecasts.items():
                    err = truth[r] - units[r] * f[ok]
                    if not np.isfinite(err).all():
                        raise ValueError(f"Invalid forecast: {name}")
                    losses[name] = pd.Series(err**2).groupby(u.day[r]).mean()
                zero = losses["mean"]
                win = (zero.index.to_numpy() - first) // u.base["window"]["step"]
                for name, loss in losses.items():
                    for part, use in (
                        ("all", win >= 0),
                        ("first8", win < 8),
                        ("last9", win >= 8),
                        ("without0", win > 0),
                    ):
                        scores.append(
                            dict(
                                model=name,
                                h=h,
                                group=group,
                                part=part,
                                mse=loss[use].mean(),
                                r2=1 - loss[use].mean() / zero[use].mean(),
                            )
                        )
                    if name not in MODELS:
                        continue
                    for ref in ("mean", "R0", "M3"):
                        delta = ((losses[ref] - loss) / zero.mean()).to_numpy()
                        row = dict(
                            model=name,
                            h=h,
                            group=group,
                            against=ref,
                            gain=delta.mean(),
                            first8=delta[win < 8].mean(),
                            last9=delta[win >= 8].mean(),
                            without0=delta[win > 0].mean(),
                        )
                        for prefix, n in (("", 1), ("family_", 3 * (len(MODELS) - 1))):
                            row[prefix + "lo"], row[prefix + "hi"] = block_bootstrap_ci(
                                delta,
                                max(20, 2 * h),
                                n_boot=c["draws"],
                                alpha=0.05 / n,
                                seed=c["seed"],
                            )
                        comparisons.append(row)
    tag = "_".join(models) + "_" + "_".join(map(str, horizons))
    dest = root / "reports" / tag
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scores).to_csv(dest / "scores.csv", index=False)
    if comparisons:
        pd.DataFrame(comparisons).to_csv(dest / "comparisons.csv", index=False)
