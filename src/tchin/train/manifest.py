"""Experiment manifest helpers: code version, environment, hashes (design §7, SPEC-§9-01 experiment records).

# REQ: SPEC-§9-06 (config/hash/source snapshot/seed/clock/code version in the run manifest)

Every run directory ``experiments/<run_id>/`` gets a ``manifest.json`` built from these pieces so a result can
be traced to its data snapshot (sha256), code commit, seeds and package versions.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGES: tuple[str, ...] = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "statsmodels",
                             "arch", "pyarrow", "PyYAML", "threadpoolctl")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_lf(path: str | Path) -> str:
    """sha256 of a text file after normalizing line endings to LF (CRLF and lone CR -> LF).

    # REQ: SPEC-§9-06 — config hashes must not depend on the working copy's line endings (git autocrlf).
    """
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
                             check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout


def git_info() -> dict:
    """{"git_commit": HEAD sha or "unknown", "git_dirty": bool (tracked or untracked changes present)}."""
    head = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "git_commit": head.strip() if head else "unknown",
        "git_dirty": bool(status.strip()) if status is not None else True,
    }


def package_versions(names=PACKAGES) -> dict[str, str]:
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def environment() -> dict:
    return {"python": sys.version, "platform": platform.platform(), "packages": package_versions()}


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
                          encoding="utf-8")
