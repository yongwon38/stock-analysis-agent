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
    bash = [m for m in cfg["hooks"]["PreToolUse"] if m["matcher"] == "Bash"]
    assert bash and "guard_bash" in bash[0]["hooks"][0]["command"]
