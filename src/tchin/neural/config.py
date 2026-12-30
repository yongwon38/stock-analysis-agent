from pathlib import Path

import yaml

CONFIG = Path("configs/neural_fd_gl_chin.yaml")
OUT = Path("experiments/neural_fd_gl_chin/artifacts")
BASE = Path("experiments/fd_gl_chin/artifacts/final_2.npz")
MODELS = ("N0", "N0-B", "N1", "N2", "N3-A", "N3-B", "N4", "N5", "N6", "N7", "MLP", "N3-B+TCN")
TEMPORAL = ("N6", "N7", "N3-B+TCN")


def read(path=CONFIG):
    c = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in (
        "embedding",
        "rank",
        "context",
        "hidden",
        "blocks",
        "batch_size",
        "epochs",
        "patience",
        "draws",
        "lookback",
        "half_life",
    ):
        if not isinstance(c[key], int) or c[key] < 1:
            raise ValueError(key)
    if not (0 <= c["eta"] <= 1 and 0 <= c["rho_max"] <= 1 and c["lr"] > 0):
        raise ValueError("Invalid gate or learning rate")
    if c["horizons"] != [1, 5, 20] or c["half_life"] != 1250:
        raise ValueError("Keep the FD comparison horizons and half life fixed")
    return c
