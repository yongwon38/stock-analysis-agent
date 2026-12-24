"""Serving contract (RA-SPEC §11, §12): as-of inputs, artifact registry, historical-mean fallback, drift check.

Nothing here is deployed, scheduled or connected to orders.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def as_of(observations: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Latest value per column among observations with available_at <= cutoff. Unknown availability is dropped."""
    # REQ: RA-SPEC-§3 (cutoff, publication time, vintage)
    if cutoff.tzinfo is None:
        raise ValueError("the cutoff needs a time zone")
    seen = observations[pd.to_datetime(observations["available_at"], utc=True) <= cutoff.tz_convert("UTC")]
    return seen.sort_values(["event_time", "available_at"]).groupby("column", as_index=False).last()


@dataclass(frozen=True)
class Artifact:
    model_id: str
    config_hash: str
    train_snapshot_hash: str
    fitted_until: str
    file: str
    sha256: str


class Registry:
    """Append-only list of saved models. A changed file is refused at load time."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.index = self.root / "registry.json"

    def entries(self) -> list[Artifact]:
        return [Artifact(**e) for e in json.loads(self.index.read_text(encoding="utf-8"))] if self.index.exists() else []

    def add(self, model_id: str, payload: bytes, config_hash: str, snapshot_hash: str, fitted_until: str) -> Artifact:
        old = self.entries()
        if any(e.model_id == model_id for e in old):
            raise ValueError(f"{model_id} is already registered; models are never overwritten")
        self.root.mkdir(parents=True, exist_ok=True)
        file = f"{model_id}.bin"
        (self.root / file).write_bytes(payload)
        a = Artifact(model_id, config_hash, snapshot_hash, fitted_until, file, hashlib.sha256(payload).hexdigest())
        self.index.write_text(json.dumps([vars(e) for e in [*old, a]], indent=1), encoding="utf-8")
        return a

    def load(self, model_id: str) -> bytes:
        e = next((e for e in self.entries() if e.model_id == model_id), None)
        if e is None:
            raise KeyError(model_id)
        data = (self.root / e.file).read_bytes()
        if hashlib.sha256(data).hexdigest() != e.sha256:
            raise ValueError(f"{model_id}: the file does not match the registry")
        return data


def with_fallback(mu: float | None, m_hist: float, valid_fraction: float, min_valid: float = 0.8) -> tuple[float, str]:
    """(forecast, reason). A failed model or missing inputs return the historical mean and say so."""
    if mu is None or not np.isfinite(mu):
        return m_hist, "fallback: no finite model forecast"
    if valid_fraction < min_valid:
        return m_hist, f"fallback: only {valid_fraction:.0%} of the inputs were available"
    return float(mu), "model"


def population_stability(reference: np.ndarray, recent: np.ndarray, bins: int = 10) -> float:
    """PSI of one input against its training sample; above 0.25 is commonly read as drift."""
    ref, new = reference[np.isfinite(reference)], recent[np.isfinite(recent)]
    if len(ref) < bins or len(new) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    a = np.bincount(np.searchsorted(edges, ref), minlength=len(edges) + 1) / len(ref)
    b = np.bincount(np.searchsorted(edges, new), minlength=len(edges) + 1) / len(new)
    a, b = a.clip(min=1e-4), b.clip(min=1e-4)
    return float(((b - a) * np.log(b / a)).sum())


def drift(reference: pd.DataFrame, recent: pd.DataFrame, limit: float = 0.25) -> pd.DataFrame:
    psi = pd.Series({c: population_stability(reference[c].to_numpy(float), recent[c].to_numpy(float))
                     for c in reference.columns}, name="psi")
    return psi.to_frame().assign(drift=psi > limit).sort_values("psi", ascending=False)


def pending_record(row: dict) -> dict:
    """A live forecast has no outcome yet: y_true stays null until the label matures, then it is scored."""
    return {**row, "y_true": None}
