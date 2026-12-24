"""Fit the served model once on data before the locked period and keep it as a small JSON file.

    python -m src.tchin.serving.registry      # writes models/<version>.json; refuses to overwrite

# REQ: SPEC-§8.1-04, SPEC-§4.1-06 (nothing from P is fitted or selected), SPEC-§9-06 (hashes, code version)
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tchin.models.baselines.base import TARGET_RET
from src.tchin.models.baselines.econometric import GARCHT

CONFIG = Path("configs/serving.yaml")
MODELS = Path(__file__).parent / "models"


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def matrix(ret: pd.Series, mean: float, std: float) -> pd.DataFrame:
    """The GARCH-t input: the daily log return in training units, missing days 0 (as ``prepare_X`` does)."""
    X = ((ret - mean) / std).fillna(0.0).to_frame(TARGET_RET)
    X.attrs["prepare_X"] = {"position": {d: i for i, d in enumerate(X.index.tolist())},
                            "row_positions": tuple(range(len(X))), "mean": {TARGET_RET: mean},
                            "std": {TARGET_RET: std}, "untrained": [], "winsorized": False}
    return X


def fit(ret: pd.Series, close: pd.Series, orders: dict[int, dict], until: str) -> dict:
    """Parameters and the historical mean per horizon from rows up to ``until`` only."""
    ret, close = ret.loc[:until], close.loc[:until]
    mean, std = float(ret.mean()), float(ret.std(ddof=0))
    X, out = matrix(ret, mean, std), {}
    for h, o in orders.items():
        m = GARCHT(o["p"], o["q"], horizon=h)
        m.fit(X, pd.Series(np.nan, index=X.index))
        if not m.converged_:
            raise RuntimeError(f"GARCH-t did not converge for horizon {h}")
        y = np.log(close.shift(-h) / close)  # only labels that end by ``until``
        out[str(h)] = {**o, "params": {k: float(v) for k, v in m.params_.items()}, "hist_mean": float(y.mean())}
    return {"first_day": str(ret.index[0].date()), "fitted_until": str(ret.index[-1].date()), "n": len(ret),
            "ret_mean": mean, "ret_std": std, "horizons": out}


def digest(model: dict) -> str:
    body = {k: v for k, v in model.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def load(version: str) -> dict:
    model = json.loads((MODELS / f"{version}.json").read_text(encoding="utf-8"))
    if digest(model) != model["sha256"]:
        raise ValueError(f"{version}: the file does not match its hash")
    return model


def main() -> int:
    cfg = load_config()
    path = MODELS / f"{cfg['version']}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; a served model is never overwritten")
    manifest = json.loads((Path(cfg["orders_from"]) / "manifest.json").read_text(encoding="utf-8"))
    documents = yaml.safe_load_all((Path(cfg["orders_from"]) / "config.yaml").read_text(encoding="utf-8"))
    grid = next(d["models"]["garch_t"] for d in documents if isinstance((d or {}).get("models"), dict))
    rows = [s for s in manifest["selection"] if s["model"] == "garch_t"]
    last = max(s["fold"] for s in rows)
    orders = {s["horizon"]: {k: int(grid[s["config_index"]][k]) for k in ("p", "q")} for s in rows if s["fold"] == last}
    obs = pd.read_parquet("data/clean/s0_v4/observations.parquet")
    data = pd.read_parquet("data/clean/s0_v4/dataset.parquet", columns=["trade_date", TARGET_RET])
    ret = data.set_index("trade_date")[TARGET_RET]
    price = obs[obs["column"] == "kr_005930_close"].set_index("event_time")["value"]
    price.index = pd.DatetimeIndex(price.index).tz_localize(None).normalize()
    close = price.reindex(ret.index)
    model = {"version": cfg["version"], "name": "GARCH-t",
             "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
             "snapshot": "s0_v4", **fit(ret, close, {h: orders[h] for h in cfg["horizons"]}, cfg["fitted_until"])}
    model["sha256"] = digest(model)
    MODELS.mkdir(exist_ok=True)
    path.write_text(json.dumps(model, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(model, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
