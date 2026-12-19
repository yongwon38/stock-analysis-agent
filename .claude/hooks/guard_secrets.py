"""PreToolUse hook: block reading .env files and writing secrets into code."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common  # noqa: E402

READ_TOOLS = {"Read": "file_path", "Grep": "path"}


def _written_text(tool_input: dict) -> str:
    parts = []
    for key in ("content", "new_string", "new_source"):
        v = tool_input.get(key)
        if isinstance(v, str):
            parts.append(v)
    edits = tool_input.get("edits")
    if isinstance(edits, list):
        for e in edits:
            if isinstance(e, dict) and isinstance(e.get("new_string"), str):
                parts.append(e["new_string"])
    return "\n".join(parts)


def main() -> int:
    event = _common.read_event()
    tool_input = event.get("tool_input")
    if not isinstance(tool_input, dict):
        return 0
    tool = event.get("tool_name")
    if tool in READ_TOOLS:
        path = tool_input.get(READ_TOOLS[tool])
        if isinstance(path, str) and _common.is_env_file(path):
            _common.emit_pre("deny", "`.env` 계열 파일은 비밀정보라 읽을 수 없습니다. 변수 이름은 `.env.example`을 보세요.")
        return 0
    if tool in ("Edit", "Write", "NotebookEdit", "MultiEdit"):
        names = _common.find_secrets(_written_text(tool_input))
        if names:
            _common.emit_pre("deny", "비밀정보로 보이는 값(%s)이 포함되어 있습니다. "
                             "`.env`/GitHub Secrets에 두고 `os.environ`으로 읽으세요." % ", ".join(names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
