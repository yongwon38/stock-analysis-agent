"""Offline S0 research. --check never calls a fitting routine."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .config import BASE, CONFIG, MODELS, OUT, read
from .dataset import Panel, split
from .evaluation import combine, evaluate
from .model import Predictor


@torch.no_grad()
def check(c):
    torch.manual_seed(c["seed"])
    x = torch.randn(3, c["lookback"], 36)
    mask = torch.ones(x.shape[:2], dtype=torch.bool)
    for name in MODELS[2:]:
        y, reg = Predictor(name, c).eval()(x, mask)
        if y.shape != (3,) or not torch.isfinite(y).all() or not torch.isfinite(reg):
            raise ValueError(name)
    with np.load(BASE) as base:
        for h in c["horizons"]:
            for key in ("M0", "M3"):
                if base[f"{key}/A/{h}"].shape != base["at"].shape:
                    raise ValueError("Invalid N0 archive")
    print("OK: CPU forward, N0 archive shapes. No training or raw panel load.")


def folder(c, kind):
    digest = hashlib.sha256(json.dumps(c, sort_keys=True).encode())
    for file in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(file.read_bytes())
    key = digest.hexdigest()[:16]
    path = OUT / kind / key
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(c, indent=2), encoding="utf-8")
    print(path, flush=True)
    return path


def train_windows(s, c, root, name, h):
    from src.tchin.gl.run_derived import bounds

    from .train import fit, mse_control

    u = s.u
    j = u.hs.index(h)
    y = (s.ze if name == "N7" else s.zu)[:, j]
    previous = []
    for k in range(17):
        start, end = bounds(u, k)
        parts = split(u, start, end, h, y)
        at = parts["test"]
        path = root / f"{name}_{h}_{k}.npz"
        if path.exists():
            with np.load(path) as a:
                if not np.array_equal(at, a["at"]):
                    raise ValueError("Incompatible cached rows")
                if name == "N7":
                    previous.append((at, a["raw"]))
            continue
        print(name, h, k, flush=True)
        if name == "N0-B":
            raw, info = mse_control(s, k, h, y)
        else:
            # Map the original row indices to the prefix within each stock.
            near = u.day < end
            sub = {key: np.searchsorted(np.flatnonzero(near), rows) for key, rows in parts.items()}
            panel = Panel(
                u.x[h][np.ix_(near, s.L.cols)], y[near], u.stock[near], u.day[near], s.dev
            )
            raw, info = fit(name, panel, sub, c, path.with_suffix(".pt"))
            del panel
        forecast = raw
        if name == "N7":
            forecast, info["gamma"] = combine(s, j, at, raw, previous, start)
            previous.append((at, raw))
        if forecast.shape != at.shape:
            raise ValueError("Mismatched test window")
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            at=at,
            forecast=forecast,
            raw=raw,
            metadata=json.dumps(info, default=lambda v: v.item()),
        )
        tmp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group()
    for flag in ("check", "train", "evaluate", "synthetic"):
        action.add_argument("--" + flag, action="store_true")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--model", choices=MODELS)
    choice.add_argument("--all", action="store_true")
    parser.add_argument("--horizon", type=int, choices=(1, 5, 20))
    parser.add_argument("--config", type=Path, default=CONFIG)
    a = parser.parse_args(argv)
    if not any((a.check, a.train, a.evaluate, a.synthetic)):
        parser.print_help()
        return
    c = read(a.config)
    if a.check:
        check(c)
        return
    if a.train and not (a.model or a.all):
        parser.error("--train requires --model or --all")
    models = (a.model,) if a.model else MODELS
    hs = [a.horizon] if a.horizon else c["horizons"]
    if a.train and a.model == "N0":
        check(c)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.synthetic:
        from .synthetic import run

        if a.horizon or a.model in MODELS[:2]:
            parser.error("Synthetic scenarios support neural predictors only and no horizon")
        run(c, folder(c, "synthetic"), [m for m in models if m in MODELS[2:]], device)
        return
    from src.tchin.gl.run_fd_gl import Setup

    s = Setup(device)
    if (
        str(s.u.d.dates[-1].date()) != "2024-12-18"
        or s.u.hs != c["horizons"]
        or s.L.n_main != 24
        or len(s.L.cols) != 36
        or [s.L.names[i] for i in (4, 5, 29)] != ["vol20", "volume60", "shock_vix"]
    ):
        raise ValueError("Incompatible FD panel")
    root = folder(c, "real")
    if a.evaluate:
        evaluate(s, c, root, models, hs)
        return
    for name in models:
        if name != "N0":
            for h in hs:
                train_windows(s, c, root, name, h)


if __name__ == "__main__":
    main()
