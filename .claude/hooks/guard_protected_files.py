"""PreToolUse hook: block/confirm edits to protected files."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common  # noqa: E402


def main() -> int:
    event = _common.read_event()
    tool_input = event.get("tool_input")
    if not isinstance(tool_input, dict):
        return 0
    path = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not isinstance(path, str):
        return 0
    rel = _common.rel_path(path, _common.project_root(event))
    if rel is None:
        return 0
    level = _common.protection_level(rel)
    if level == "deny":
        _common.emit_pre("deny", "%s은(는) 사용자가 직접 수정해야 하는 보호 파일입니다 (단계·한도·hook 설정)." % rel)
    elif level == "ask":
        _common.emit_pre("ask", "%s은(는) 위험관리/실전 주문 코드입니다. 이 수정을 승인하시겠습니까?" % rel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
