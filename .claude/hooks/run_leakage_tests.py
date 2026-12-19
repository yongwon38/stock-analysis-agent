"""PostToolUse hook: run leakage/data-contract tests after data-code edits."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common  # noqa: E402

TRIGGER_PREFIXES = ("src/tchin/data/", "src/tchin/train/walk_forward", "services/data_gateway/", "pipelines/")
LEAKAGE_TESTS = ("tests/test_leakage.py", "tests/integration/test_market_data_quality.py")
TIMEOUT_SEC = 180
TOOLS = ("Edit", "Write", "MultiEdit", "NotebookEdit")


def _python(root: str) -> str:
    for cand in (os.path.join(root, ".venv", "Scripts", "python.exe"),
                 os.path.join(root, ".venv", "bin", "python")):
        if os.path.isfile(cand):
            return cand
    return sys.executable


def main() -> int:
    event = _common.read_event()
    if event.get("tool_name") not in TOOLS:
        return 0
    tool_input = event.get("tool_input")
    if not isinstance(tool_input, dict):
        return 0
    path = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not isinstance(path, str):
        return 0
    root = _common.project_root(event)
    rel = _common.rel_path(path, root)
    if rel is None:
        return 0
    rel = rel.replace("\\", "/").lower()
    if not any(rel.startswith(p.lower()) for p in TRIGGER_PREFIXES):
        return 0
    tests = [t for t in LEAKAGE_TESTS if os.path.isfile(os.path.join(root, *t.split("/")))]
    if not tests:
        return 0
    env = dict(os.environ)
    env["PYTHONPATH"] = root
    env["PYTHONUTF8"] = "1"
    cmd = [_python(root), "-m", "pytest"] + tests + ["-q", "-x", "-p", "no:cacheprovider"]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              cwd=root, env=env, timeout=TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        _common.emit_post_block("누수 테스트가 %d초 안에 끝나지 않았습니다" % TIMEOUT_SEC)
        return 0
    except OSError as e:
        _common.emit_post_block("누수 테스트를 실행하지 못했습니다: %s" % e)
        return 0
    if proc.returncode != 0:
        text = proc.stdout.decode("utf-8", errors="replace")
        tail = "\n".join(text.splitlines()[-30:])
        _common.emit_post_block("누수/데이터 계약 테스트 실패:\n" + tail)
    return 0


if __name__ == "__main__":
    sys.exit(main())
