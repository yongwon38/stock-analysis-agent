"""The re-made forecasts against the saved ones: largest difference in every window, and Samsung's R2 by the saved test's own scorer.
python -m experiments.gl_chin_diagnosis.check_scores"""
import numpy as np
import pandas as pd

from experiments.gl_chin_diagnosis import diagnose as dg
from src.tchin.gl import run_ds as ds


def main() -> None:
    u = dg.setup()
    at, F, rows = [], {}, []
    for k in dg.WINDOWS:
        old, new = np.load(f"experiments/gl_chin_derived/artifacts/window_{k:02d}.npz"), np.load(dg.ART / f"real_{k:02d}.npz")
        np.testing.assert_array_equal(old["at"], new["at"])
        at.append(new["at"])
        for a, b in (("static_F4/G", "static"), ("temporal_F4/G", "temporal"), ("temporal_F4/GSL", "temporal_GSL")):
            for h in u.hs:
                x, y = old[f"{a}/{h}"], new[f"{b}/{h}"]
                rows.append({"window": k, "model": b, "h": h, "largest_difference": np.nanmax(np.abs(x - y)), "correlation": np.corrcoef(x, y)[0, 1] if x.std() > 0 else np.nan})
        for n, q, m in ((f"saved {a}", old, a) for a in ("static_F4/G", "temporal_F4/G", "temporal_F4/GSL")):
            F.setdefault(n, []).append(np.column_stack([q[f"{m}/{h}"] for h in u.hs]))
        for m in ("static", "temporal", "temporal_GSL", "only_stock_columns", "samsung_r0_columns"):
            F.setdefault(f"new {m}", []).append(np.column_stack([new[f"{m}/{h}"] for h in u.hs]))
    t = pd.DataFrame(rows)
    t.to_csv(dg.OUT / "check_forecasts.csv", index=False)
    print(t.groupby(["model", "h"])["largest_difference"].agg(["median", "max"]).round(5), "\n", t.sort_values("largest_difference").tail(8))
    s, _ = ds.samsung(u, np.concatenate(at), {k: np.concatenate(v) for k, v in F.items()})
    s.to_csv(dg.OUT / "check_scores.csv", index=False)
    print((100 * s.pivot(index="model", columns="h", values="r2")).round(2))


if __name__ == "__main__":
    main()
