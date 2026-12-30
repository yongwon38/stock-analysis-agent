"""Descriptive identities, ablations and predeclared paired tests. No estimation."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .extract import D, R, save


def average_day(d, x):
    counts = np.bincount(d)
    return np.bincount(d, weights=x)[counts > 0] / counts[counts > 0]


def bootstrap(series, rule):
    # The same circular moving blocks as the original, using partial sums.
    x = np.column_stack(series)
    n = len(x)
    b = rule["block"]
    rng = np.random.default_rng(R["seed"])
    p = np.vstack((np.zeros(x.shape[1]), np.cumsum(np.vstack((x, x[:b])), axis=0)))
    sims = []
    for _ in range(rule["draws"] // 100):
        start = rng.integers(0, n, (100, (n + b - 1) // b))
        end = start + b
        end[:, -1] = start[:, -1] + (n - 1) % b + 1
        sims.append((p[end] - p[start]).sum(1) / n)
    a = rule["alpha"] / 2
    return np.quantile(
        np.vstack(sims), [a, 1 - a, a / rule["family"], 1 - a / rule["family"]], axis=0
    ).T


def moments(y, f, w, level, yc, fc):
    def avg(v):
        return np.sum(w * v)

    def cov(a, b):
        return avg((a - avg(a)) * (b - avg(b)))

    def corr(a, b):
        denom = (cov(a, a) * cov(b, b)) ** 0.5
        return cov(a, b) / denom if denom > 0 and np.ptp(a) and np.ptp(b) else np.nan

    base = avg(y * y)
    mse = avg((y - f) ** 2)
    my, mf = avg(y), avg(f)
    var = cov(f, f)
    slope = cov(y, f) / var if np.ptp(f) > 0 else np.nan
    y0, f0 = y - yc, f - fc
    common = avg(yc**2 - (yc - fc) ** 2)
    specific = avg(y0**2 - (y0 - f0) ** 2)
    cross = 2 * avg(yc * y0 - (yc - fc) * (y0 - f0))
    a = avg((y - level) ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(
            n=len(y),
            mean_y=my,
            mean_f=mf,
            sd_f=var**0.5,
            sd_y=cov(y, y) ** 0.5,
            pearson=corr(y, f),
            spearman=corr(rankdata(y), rankdata(f)),
            slope=slope,
            intercept=my - slope * mf,
            mse=mse,
            base=base,
            r2=1 - mse / base,
            level=(base - a) / base,
            movement=(a - mse) / base,
            direction=2 * cov(y, f) / base,
            size=var / base,
            bias=((my - mf) ** 2 - my**2) / base,
            common=common / base,
            own=specific / base,
            cross=cross / base,
            common_sd=cov(fc, fc) ** 0.5,
            own_sd=cov(f0, f0) ** 0.5,
        )


def group(data, group, models):
    samsung = group == "Samsung"
    y = data["raw"] if samsung else data["z"]
    mask = data["sam"] == samsung
    ok = mask & np.isfinite(y)
    y = y[ok]
    scale = data["unit"][ok] if samsung else 1.0
    d, k, sym = [data[c][ok] for c in ("day", "win", "symbol")]
    count = np.bincount(d)
    yc = np.bincount(d, y)[d] / count[d]
    scopes = {"all": np.ones(len(d), bool), "first8": k < 8, "last9": k >= 8, "without0": k > 0}
    scopes.update({f"w{i:02}": k == i for i in range(17)})
    sections = []
    for tag, m in scopes.items():
        ix = np.flatnonzero(m)
        weight = 1 / count[d[ix]]
        sections.append((tag, "", ix, weight / weight.sum()))
    for stock, ix in pd.Series(sym).groupby(sym).indices.items():
        for tag in R["parts"][:4]:
            j = ix[scopes[tag][ix]]
            if len(j):
                sections.append((tag, stock, j, np.full(len(j), 1 / len(j))))
    stats = []
    losses = {}
    calendar = []
    for tag, _, ix, _w in sections[:21]:
        dates = data["dates"][d[ix]]
        calendar.append(
            dict(
                group=group,
                part=tag,
                start=dates.min(),
                end=dates.max(),
                rows=len(ix),
                days=len(np.unique(d[ix])),
                stocks=len(np.unique(sym[ix])),
            )
        )
    for name in models:
        pred = data[name]
        level = pd.Series(pred[mask]).groupby(data["win"][mask]).mean().to_numpy()[k] * scale
        f = pred[ok] * scale
        assert np.isfinite(f).all()
        fc = np.bincount(d, f)[d] / count[d]
        losses[name] = average_day(d, (y - f) ** 2)
        for tag, stock, ix, w in sections:
            values = moments(y[ix], f[ix], w, level[ix], yc[ix], fc[ix])
            stats.append(dict(group=group, part=tag, symbol=stock, model=name, **values))
    stats = pd.DataFrame(stats)
    for v in (
        stats.direction - stats["size"] - stats.bias,
        stats.level + stats.movement,
        stats.common + stats.own + stats.cross,
    ):
        np.testing.assert_allclose(stats.r2, v, atol=1e-9)
    summary = stats[stats.symbol == ""]
    assert summary.cross.abs().max() < 1e-10
    pivot = summary.pivot(index="part", columns="model", values="r2")
    rule = R["comparisons"]
    pairs = rule["pairs"] + [
        (a, a + "." + v) for a in R["replay"]["models"] for v in R["replay"]["variants"]
    ]
    assert len(pairs) == rule["family"]
    base = average_day(d, y * y).mean()
    delta = [(losses[b] - losses[a]) / base for a, b in pairs]
    ci = bootstrap(delta, rule)
    tests = []
    for (a, b), (lo, hi, fl, fh) in zip(pairs, ci, strict=True):
        diff = pivot[a] - pivot[b]
        stable = all(diff[v] * diff["all"] > 0 for v in R["parts"][1:4])
        strength = (
            "strong" if stable and fl * fh > 0 else "moderate" if stable or lo * hi > 0 else "weak"
        )
        tests.append(
            dict(
                group=group,
                model=a,
                against=b,
                gain=diff["all"],
                lo=lo,
                hi=hi,
                family_lo=fl,
                family_hi=fh,
                first8=diff.first8,
                last9=diff.last9,
                without0=diff.without0,
                positive_windows=int((diff.filter(regex="^w[0-9]") > 0).sum()),
                strength=strength,
            )
        )
    return stats, calendar, tests


def main():
    with np.load(D / "inputs.npz") as archive:
        data = dict(archive)
    models = R["models"] + [
        m + "." + key for m in R["replay"]["models"] for key in R["replay"]["variants"]
    ]
    frames, calendar, tests = [], [], []
    for g in R["groups"]:
        print(g, flush=True)
        df, cal, test = group(data, g, models)
        frames.append(df)
        calendar.extend(cal)
        tests.extend(test)
    df = pd.concat(frames, ignore_index=True)
    save("calendar", calendar)
    save("contrasts", tests)
    for name, subset in (
        ("stocks", df[df.symbol != ""]),
        ("summary", df[(df.symbol == "") & df.part.isin(R["parts"][:4])]),
        ("windows", df[(df.symbol == "") & df.part.str.match("^w[0-9]")]),
    ):
        subset.to_csv(D / f"{name}.csv", index=False, float_format="%.11g")
    prior = pd.read_csv(D.parent / "phase1/scores.csv")
    match = prior[prior.model != "mean"].merge(
        df[df.symbol == ""], on=["group", "part", "model"], validate="1:1"
    )
    assert len(match) == 64
    np.testing.assert_allclose(match.r2_x, match.r2_y, atol=1e-10)
    print("Identities and phase 1 scores verified.")


if __name__ == "__main__":
    main()
