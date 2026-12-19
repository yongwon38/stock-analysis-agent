import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import pytest

REPO = Path(__file__).resolve().parents[2]
# settings.json runs hooks with the system `python` (3.8 on this PC); set HOOK_PYTHON=python to test that runtime
HOOK_PYTHON = os.environ.get("HOOK_PYTHON") or sys.executable


def decision(out) -> Optional[str]:
    if not out:
        return None
    return out.get("hookSpecificOutput", {}).get("permissionDecision")


@pytest.fixture
def fake_root(tmp_path) -> Path:
    return tmp_path


@pytest.fixture
def run_hook():
    def _run(name: str, event: dict, root: Path, env_root: bool = True) -> Optional[dict]:
        env = dict(os.environ)
        env.pop("CLAUDE_PROJECT_DIR", None)
        if env_root:
            env["CLAUDE_PROJECT_DIR"] = str(root)
        env["PYTHONUTF8"] = "1"
        script = REPO / ".claude" / "hooks" / (name + ".py")
        proc = subprocess.run(
            [HOOK_PYTHON, str(script)],
            input=json.dumps(event).encode("utf-8"),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
            cwd=str(root),
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        text = proc.stdout.decode("utf-8").strip()
        return json.loads(text) if text else None

    return _run
