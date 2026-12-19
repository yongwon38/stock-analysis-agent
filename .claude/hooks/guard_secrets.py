"""PreToolUse hook: block reading .env files and writing secrets into code."""
import fnmatch
import os
import re
import sys
from typing import List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common  # noqa: E402

READ_TOOLS = {"Read": "file_path", "Grep": "path"}
# names a Grep glob must not reach; matching only template names (.env.example ...) is fine
ENV_SAMPLES = (".env", ".env.local", ".env.production", "x.env", ".envrc")


def _expand_braces(pat: str) -> List[str]:
    m = re.search(r"\{([^{}]*)\}", pat)
    if not m:
        return [pat]
    out = []  # type: List[str]
    for alt in m.group(1).split(","):
        out.extend(_expand_braces(pat[:m.start()] + alt + pat[m.end():]))
    return out[:64]


def _glob_targets_env(glob) -> bool:
    """True when a Grep glob would select real env files (`.env`, `.env.local`, `x.env`)."""
    if not isinstance(glob, str) or not glob.strip():
        return False
    for part in re.split(r"[\s,]+", glob.strip()) if "{" not in glob else [glob.strip()]:
        for pat in _expand_braces(part):
            pat = pat.replace("\\", "/").lower().lstrip("!")
            if "env" not in pat:
                continue  # `*`, `*.py`: ripgrep never selects dotfiles/env files by name here
            base = pat.rstrip("/").split("/")[-1]
            if any(fnmatch.fnmatchcase(s, base) for s in ENV_SAMPLES):
                return True
    return False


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
        hit = isinstance(path, str) and _common.is_env_file(path)
        if tool == "Grep" and _glob_targets_env(tool_input.get("glob")):
            hit = True
        if hit:
            _common.emit_pre("deny", "`.env` 계열 파일은 비밀정보라 읽을 수 없습니다. 변수 이름은 `.env.example`을 보세요. "
                             "다른 파일 검색(glob `*.py`, `*` 등)은 허용됩니다.")
        return 0
    if tool in ("Edit", "Write", "NotebookEdit", "MultiEdit"):
        names = _common.find_secrets(_written_text(tool_input))
        if names:
            _common.emit_pre("deny", "비밀정보로 보이는 값(%s)이 포함되어 있습니다. "
                             "`.env`/GitHub Secrets에 두고 `os.environ`으로 읽으세요." % ", ".join(names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
