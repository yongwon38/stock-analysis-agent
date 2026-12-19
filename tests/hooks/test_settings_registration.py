import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_all_hooks_registered_and_exist():
    cfg = json.loads((REPO / ".claude" / "settings.json").read_text(encoding="utf-8"))
    commands = [h["command"] for ev in cfg["hooks"].values() for m in ev for h in m["hooks"]]
    names = {re.search(r"hooks/(\w+)\.py", c).group(1) for c in commands}
    assert names == {"guard_protected_files", "guard_secrets", "guard_bash", "run_leakage_tests", "session_context"}
    for n in names:
        assert (REPO / ".claude" / "hooks" / f"{n}.py").exists()
    assert all("PYTHONUTF8=1" in c and "$CLAUDE_PROJECT_DIR" in c for c in commands)
    shell = [m for m in cfg["hooks"]["PreToolUse"] if "guard_bash" in m["hooks"][0]["command"]]
    assert len(shell) == 1
    assert set(shell[0]["matcher"].split("|")) == {"Bash", "PowerShell"}  # PowerShell tool is guarded too
    for m in cfg["hooks"]["PreToolUse"] + cfg["hooks"]["PostToolUse"]:
        if "Edit" in m.get("matcher", "").split("|"):
            assert "MultiEdit" in m["matcher"].split("|")
