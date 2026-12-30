"""One-day single-factor comparisons. Reuse phase 1 optimizer and bounded loader."""

import hashlib
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

from src.tchin.neural import train
from src.tchin.neural.dataset import Panel, split

from ..diagnosis import extract as ex

D = Path(__file__).parent
OUT = D / "artifacts"
RULE = Path("configs/neural_fd_gl_chin_training.yaml").read_text(encoding="utf8")
assert (
    hashlib.sha256(RULE.encode()).hexdigest()
    == "d2678809b76c805b075ff2e74e1d3b99a2bb662afab8fc07582cb9973cc4bf4c"
)
R = yaml.safe_load(RULE)
BASE = ex.read(R["base"])
assert BASE == ex.C and R["cutoff"] == ex.R["cutoff"] and BASE["seed"] == R["seed"] == 0
PARENTS = R["parents"]
VAR = R["variants"]
K = range(R["windows"])


def save(name, rows):
    pd.DataFrame(rows).to_csv(D / (name + ".csv"), index=False, float_format="%.14g")


def settings(tag):
    return {**BASE, "rms": False, **({} if not tag else VAR[tag])}


class TrainingPanel(Panel):
    def scale(self, rows):
        super().scale(rows)
        if self.rms:
            scale = self.z[torch.as_tensor(rows, device=self.x.device)].square().mean(0).sqrt()
            self.z /= torch.where(scale > 0, scale, 1)
            self.scales.append(scale.cpu().numpy())


def bounded_load():
    # Never request a next-day label on the cutoff date, even transiently.
    original = pd.read_parquet

    def projected(path, **kw):
        cols = kw.get("columns", [])
        if "y_h1" not in cols:
            return original(path, **kw)
        cutoff = pd.Timestamp(R["cutoff"])
        before = original(
            path, columns=["symbol", "trade_date", "y_h1"], filters=[("trade_date", "<", cutoff)]
        )
        inputs = original(path, columns=[x for x in cols if x != "y_h1"], filters=kw["filters"])
        return inputs.merge(
            before, on=["symbol", "trade_date"], how="left", validate="1:1", sort=False
        )

    with patch.object(ex, "save", save), patch.object(pd, "read_parquet", projected):
        return ex.load()


def fit_trace(name, p, parts, c, path):
    curve = []
    daily = train.daily

    def record(*args):
        d, loss = daily(*args)
        curve.append(loss.mean().item())
        return d, loss

    p.rms = c["rms"]
    p.scales = []
    with patch.object(train, "daily", record):
        f, info = train.fit(name, p, parts, c, path)
    assert info["best_epoch"] == np.argmin(curve) + 1 and min(curve) == info["validation_mse"]
    assert len(curve) == min(c["epochs"], info["best_epoch"] + c["patience"])
    return f, info, curve


def run_one(u, k, name, tag):
    path = OUT / f"{name}_{tag or 'replay'}_{k}.npz"
    start, end = ex.rd.bounds(u, k)
    parts = split(u, start, end, 1, u.zu)
    assert u.base["window"]["search"] == 250
    for part, rows in parts.items():
        if part != "test":
            assert not u.samsung[rows].any() and u.member[rows].all()
            assert u.day[rows].max() + 1 < start - (250 if part == "fit" else 0)
    at = parts["test"]
    assert np.array_equal(at, u.at[u.win == k])
    c = settings(tag)
    if not path.exists():
        t = time.perf_counter()
        near = np.flatnonzero(u.day < end)
        sub = {key: np.searchsorted(near, v) for key, v in parts.items()}
        p = TrainingPanel(
            u.x[1][np.ix_(near, u.cols)], u.zu[near], u.stock[near], u.day[near], ex.DEVICE
        )
        ckpt = path.with_suffix(".pt")
        if ckpt.exists():
            raise RuntimeError("Incomplete checkpoint; do not silently resume without curve")
        f, info, curve = fit_trace(name, p, sub, c, ckpt)
        torch.cuda.synchronize()
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            at=at,
            forecast=f,
            curve=curve,
            seconds=time.perf_counter() - t,
            scales=p.scales,
            **info,
        )
        tmp.replace(path)
    with np.load(path) as data:
        np.testing.assert_array_equal(data["at"], at)
        row = dict(
            parent=name,
            variant=tag or "replay",
            window=k,
            fit=len(parts["fit"]),
            search=len(parts["search"]),
            refit=len(parts["refit"]),
            test=len(at),
            fit_days=len(np.unique(u.day[parts["fit"]])),
            refit_days=len(np.unique(u.day[parts["refit"]])),
            columns=24 if name == "N2" else 36,
            decay=c["weight_decay"],
            patience=c["patience"],
            rms=c["rms"],
            **{key: data[key].item() for key in ("seconds", "best_epoch", "validation_mse")},
        )
        return row, data["forecast"], data["curve"], data["scales"]


def reproduce(u):
    rows = []
    rule = R["replay"]
    for name in PARENTS:
        k = rule["window"]
        row, f, _, _ = run_one(u, k, name, "")
        with np.load(ex.ROOT / f"{name}_1_{k}.npz") as old:
            at = old["at"]
            np.testing.assert_array_equal(at, u.at[u.win == k])
            g = old["forecast"].astype(float)
        ref = pd.read_csv(D.parent / "phase1/settings.csv")
        epoch = int(ref.loc[(ref.model == name) & (ref.window == k), "best_epoch"].item())
        row.update(old_epoch=epoch, max_abs=np.max(abs(f - g)))
        for sam, y, unit, label in [
            (False, u.z, np.ones_like(u.z), "panel"),
            (True, u.raw, u.unit, "sam"),
        ]:
            ok = (u.samsung[at] == sam) & np.isfinite(y[at])
            t = at[ok]
            w = 1 / np.bincount(u.day[t])[u.day[t]]
            row[label] = (
                100
                * np.sum(w * ((y[t] - g[ok] * unit[t]) ** 2 - (y[t] - f[ok] * unit[t]) ** 2))
                / np.sum(w * y[t] ** 2)
            )
        rows.append(row)
    save("replay", rows)
    print([(x["parent"], x["max_abs"], x["panel"], x["sam"]) for x in rows], flush=True)
    for x in rows:
        assert x["old_epoch"] == x["best_epoch"] and x["max_abs"] <= rule["max_abs"]
        assert max(abs(x["panel"]), abs(x["sam"])) <= rule["max_abs_gain_pp"]


def main():
    t = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    u = bounded_load()
    reproduce(u)
    rows, losses, scales = [], [], []
    for k in K:
        for name in PARENTS:
            for tag in VAR:
                row, _, curve, s = run_one(u, k, name, tag)
                rows.append(row)
                key = dict(parent=name, variant=tag, window=k)
                losses.extend(
                    dict(**key, epoch=i, validation_mse=x) for i, x in enumerate(curve, 1)
                )
                if tag == "A":
                    for phase, v in zip(["fit", "refit"], s, strict=True):
                        scales.extend(
                            dict(**key, phase=phase, column=i, rms=x)
                            for i, x in enumerate(v[: row["columns"]])
                        )
        if k == 0:
            sec = sum(x["seconds"] for x in rows)
            estimate = sum(
                x["seconds"]
                * sum(
                    np.unique(u.day[u.member & (u.day < ex.rd.bounds(u, j)[0] - 1)]).size for j in K
                )
                / x["refit_days"]
                for x in rows
            )
            save(
                "projection",
                [dict(first_seconds=sec, flat_seconds=17 * sec, days_scaled_seconds=estimate)],
            )
            print("first/flat/adjusted", sec, 17 * sec, estimate, flush=True)
            if estimate > 90 * 60:
                raise RuntimeError("Time budget review")
        print(k, round(time.perf_counter() - t, 1), flush=True)
    save("settings", rows)
    save("curves", losses)
    save("scales", scales)


if __name__ == "__main__":
    main()
