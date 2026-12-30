"""Check exported arithmetic by independent daily aggregation and expanding sums."""

import numpy as np
import pandas as pd

from .analyse import ALL, NEW, RAW, load, parent
from .run import BASE, K, R, save
from .tables import read


def main():
    data = load()
    alpha = read("coefficients").pivot(index="window", columns="model", values="alpha")
    exported = read("scores").set_index(["group", "part", "model"]).sort_index()
    oracle = read("oracle").set_index(["group", "model"])
    assert len(exported) == 2 * 21 * len(ALL)
    for group, yname in [("99", "z"), ("Samsung", "raw")]:
        ok = (data["sam"] == (group == "Samsung")) & np.isfinite(data[yname])
        unit = data["unit"][ok] if group == "Samsung" else 1.0
        y = data[yname][ok]
        day = data["day"][ok]
        win = data["win"][ok]
        f = pd.DataFrame({m: data[m][ok] * unit for m in ["M3", "R0", *RAW]})
        product = f.mul(y, axis=0).groupby(day).mean()
        square = (f * f).groupby(day).mean()
        if group == "99":
            # Exploratory reconciliation only. Keep the full-sample mean fixed
            # instead of shrinking the complete forecast above historical mean.
            centered = []
            for m in ("N2", "N3-B"):
                mean = f[m].groupby(day).mean().mean()
                slope = exported.loc[(group, "all", m), "slope"].clip(0, 1)
                fitted = mean + slope * (f[m] - mean)
                delta = ((y - f[m]) ** 2 - (y - fitted) ** 2).groupby(day).mean().mean()
                gain = 100 * delta / pd.Series(y**2).groupby(day).mean().mean()
                centered.append(
                    dict(
                        model=m,
                        mean=mean,
                        slope=slope,
                        gain=gain,
                        status="exploratory hindsight only",
                    )
                )
            save("exploratory_centered", centered)
            for k in K:
                first = data["day"][data["win"] == k].min()
                ix = product.index < first - 1
                expected = (
                    (product.loc[ix, RAW].sum() / square.loc[ix, RAW].sum()).clip(0, 1).fillna(1)
                )
                np.testing.assert_allclose(expected, alpha.loc[k, RAW], rtol=0, atol=1e-12)
        ref = (product[RAW].sum() / square[RAW].sum()).clip(0, 1)
        for m in RAW:
            np.testing.assert_allclose(oracle.loc[(group, m), "alpha"], ref[m], atol=1e-12, rtol=0)
            f[m + "~"] = f[m] * alpha[m].to_numpy()[win]
        loss = f.sub(y, axis=0).pow(2)
        loss["base"] = y * y
        daily = loss.groupby(day).mean()
        k = pd.Series(win).groupby(day).first()
        for part in exported.loc[group].index.unique(level=0):
            mask = {"all": k >= 0, "first8": k < 8, "last9": k >= 8, "without0": k > 0}.get(part)
            if mask is None:
                mask = k == int(part[1:])
            sums = daily.loc[mask].sum()
            recalculated = 100 * (1 - sums[ALL] / sums["base"])
            np.testing.assert_allclose(
                recalculated, exported.loc[(group, part), "r2"].reindex(ALL), atol=1e-9, rtol=0
            )
    settings = read("settings")
    assert len(settings) == len(NEW) * len(K)
    for row in settings.itertuples():
        assert row.decay == (0.001 if row.variant == "B" else 0.0001)
        assert row.rms == (row.variant == "A")
        assert row.patience == (10 if row.variant == "C" else 5)
    for m in NEW:
        if m.endswith("_C"):
            for w in read("schedule").query("model == @m and changed == 0").window:
                ix = data["win"] == w
                np.testing.assert_allclose(
                    data[m][ix], data[parent(m)][ix], rtol=0, atol=R["replay"]["max_abs"]
                )
    scales = read("scales")
    summary = []
    for name, g in scales.groupby("parent"):
        rms = g.pivot(index=["window", "column"], columns="phase", values="rms")
        summary.append(
            dict(
                model=name,
                minimum=rms.min().min(),
                maximum=rms.max().max(),
                max_refit_difference=(rms.fit - rms.refit).abs().max(),
            )
        )
    save("scale_summary", summary)
    save(
        "audit",
        [
            dict(
                scores=len(exported),
                calibrations=alpha.size,
                windows=len(K),
                training_runs=len(settings),
                curves=len(read("curves")),
                total_seconds=settings.seconds.sum(),
                replay_seconds=read("replay").seconds.sum(),
                seed=R["seed"],
                horizon=R["horizon"],
                half_life=BASE["half_life"],
                max_epochs=BASE["epochs"],
                lr=BASE["lr"],
                batch_size=BASE["batch_size"],
                patience=BASE["patience"],
                search_days=250,
                family=R["inference"]["family"],
                draws=R["inference"]["draws"],
                contrasts=len(read("intervals")) // 4,
                tie=R["decision"]["tie_pp"],
            )
        ],
    )
    print("Checked all daily scores, calibration coefficients, settings and unchanged refits.")


if __name__ == "__main__":
    main()
