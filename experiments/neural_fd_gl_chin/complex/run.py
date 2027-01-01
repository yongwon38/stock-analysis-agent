"""Train N4, N5, N6 on all 17 windows, 1 day. Rules: configs/neural_fd_gl_chin_complex.yaml. Finished windows are kept; run again to go on."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..training import run as tr

D = Path(__file__).parent
OUT = D / "artifacts"
R = yaml.safe_load(Path("configs/neural_fd_gl_chin_complex.yaml").read_text(encoding="utf8"))
K = range(R["windows"])
SESSION = 112 * 60  # one background command may run for two hours


def save(name, rows):
    pd.DataFrame(rows).to_csv(D / (name + ".csv"), index=False, float_format="%.14g")


def spent():
    return sum(float(np.load(p)["seconds"]) for p in OUT.glob("N[456]_replay_*.npz") if ".tmp" not in p.name)


def main():
    t = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    assert R["cutoff"] == tr.R["cutoff"] and R["seed"] == tr.BASE["seed"] == 0
    tr.OUT, tr.save = OUT, lambda *a, **k: None  # own folder; do not rewrite the tables of the training test
    for p in OUT.glob("*.pt"):  # a window cut off in the middle starts again from its seed
        if not p.with_suffix(".npz").exists():
            p.unlink()
    u = tr.bounded_load()
    rule = R["replay"]
    _, f, _, _ = tr.run_one(u, rule["window"], rule["model"], "")
    with np.load(tr.ex.ROOT / f"{rule['model']}_1_{rule['window']}.npz") as old:
        gap = float(np.abs(f - old["forecast"]).max())
    print("replay", gap, flush=True)
    assert gap <= rule["max_abs"]
    rows, curves, last = [], [], 0.0
    for name in R["order"]:
        for k in K:
            if not (OUT / f"{name}_replay_{k}.npz").exists():
                used = spent()
                if used > R["budget"]["minutes"] * 60:
                    print("BUDGET", round(used / 60, 1), "min used, stopped before", name, k, flush=True)
                    sys.exit(3)
                if time.perf_counter() - t + 1.5 * last > SESSION:
                    print("CONTINUE: run again, stopped before", name, k, flush=True)
                    sys.exit(4)
            a = time.perf_counter()
            row, _, curve, _ = tr.run_one(u, k, name, "")
            last = time.perf_counter() - a
            row["model"] = row.pop("parent")
            rows.append(row)
            curves.extend(dict(model=name, window=k, epoch=i, validation_mse=x) for i, x in enumerate(curve, 1))
            print(name, k, "epochs", len(curve), row["best_epoch"], "s", round(row["seconds"], 1), "total min", round(spent() / 60, 1), flush=True)
    save("settings", rows)
    save("curves", curves)
    save("replay", [dict(model=rule["model"], window=rule["window"], max_abs=gap)])
    print("DONE", round(spent() / 60, 1), flush=True)


if __name__ == "__main__":
    main()
