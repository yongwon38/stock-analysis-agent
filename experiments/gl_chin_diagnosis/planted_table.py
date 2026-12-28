"""Summary of the planted signals.  python -m experiments.gl_chin_diagnosis.planted_table"""
import itertools

import numpy as np
import pandas as pd

OUT = "experiments/gl_chin_diagnosis/"


def main() -> None:
    t, p = pd.read_csv(OUT + "planted_windows.csv"), pd.read_csv(OUT + "planted_pairs.csv")
    s2 = p["signal"] == "S2"                    # the run looked for the name "sens x shock", the columns are in the order "shock x sens"; the coefficients were not kept
    p.loc[s2, "found"] = p.loc[s2, "names"].fillna("").map(lambda n: "shock_usd_krw x sens_usd_krw" in n.split("|"))
    p.loc[s2, "wrong_share"], p["true_first"] = np.nan, p["true_first"].astype(float)
    p.loc[s2, "true_first"] = np.nan
    k = ["signal", "size", "on", "model"]
    g = t.groupby(k)[["miss", "s2", "f2", "y2", "miss_common", "s2_common", "miss_own", "s2_own"]].sum()
    out = pd.DataFrame({"recovery": 1 - g["miss"] / g["s2"].where(g["s2"] > 0), "forecast_size": g["f2"] / g["y2"], "recovery_common": 1 - g["miss_common"] / g["s2_common"].where(g["s2_common"] > 0), "recovery_own": 1 - g["miss_own"] / g["s2_own"].where(g["s2_own"] > 0)})
    r = t.assign(r=1 - t["miss"] / t["s2"].where(t["s2"] > 0)).groupby(k)["r"]
    out["lowest"], out["highest"] = r.min(), r.max()
    out.reset_index().to_csv(OUT + "planted_summary.csv", index=False)
    rows = []
    for key, q in p.groupby(["signal", "size", "model"]):
        j = []
        for _, w in q.groupby("window"):
            s = [set(str(n).split("|")) if isinstance(n, str) else set() for n in w["names"]]
            j += [len(a & b) / len(a | b) for a, b in itertools.combinations(s, 2) if a | b]
        rows.append({"signal": key[0], "size": key[1], "model": key[2], "pairs": q["pairs"].median(), "wrong_share": q["wrong_share"].mean(), "found": q["found"].mean(), "true_first": q["true_first"].mean(), "jaccard_over_draws": np.mean(j) if j else np.nan, "past_mean_chosen": q["zero"].mean(), "encoder_used": (q["encoder_share"] < 1).mean()})
    pd.DataFrame(rows).to_csv(OUT + "planted_pairs_summary.csv", index=False)


if __name__ == "__main__":
    main()
