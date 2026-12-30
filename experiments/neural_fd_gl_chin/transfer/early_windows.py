"""Post-hoc M6 attribution with a fixed full-period denominator. No refitting."""

import numpy as np
import pandas as pd

from .run import D, M, R, ratio, read, save


def main():
    data = read()
    valid = data["sam"] & np.isfinite(data["raw"])
    y, unit, day, window = (data[k][valid] for k in ("raw", "unit", "day", "win"))
    error = y - data["R0"][valid] * unit
    signal = data[M][valid] * unit
    weights = pd.read_csv(D / "weights.csv").set_index("window")
    ratios = weights.loc[window, M].to_numpy()
    saved = pd.read_csv(D / "signals.csv")
    scores = saved[saved.signal == M].set_index("part").past_pp
    improvement = error**2 - (error - ratios * signal) ** 2
    baseline = y @ y

    def summarize(label, mask):
        change = 100 * improvement[mask].sum()
        return dict(
            sample=label,
            days=mask.sum(),
            contribution_pp=change / baseline,
            subset_gain_pp=change / (y[mask] @ y[mask]),
        )

    rows = []
    for k in range(R["windows"]):
        old = day + 1 < R["first_test"] + k * R["step"]
        weight = ratio(error[old], signal[old])
        assert old.sum() == weights.loc[k, "past_days"]
        np.testing.assert_allclose(weight, weights.loc[k, M], atol=1e-12)
        row = summarize(f"w{k:02}", window == k)
        np.testing.assert_allclose(row["subset_gain_pp"], scores[row["sample"]], atol=1e-10)
        rows.append(dict(**row, past_days=old.sum(), ratio=weight))

    early = np.isin(window, [1, 2])
    pair = summarize("windows_1_2", early)
    rest = summarize("other_windows", ~early)
    total = summarize("all", np.ones(len(y), dtype=bool))
    np.testing.assert_allclose(total["contribution_pp"], scores["all"], atol=1e-10)
    np.testing.assert_allclose(
        pair["contribution_pp"] + rest["contribution_pp"], scores["all"], atol=1e-10
    )
    save("early_windows_exploratory", [*rows, pair, rest, total])


if __name__ == "__main__":
    main()
