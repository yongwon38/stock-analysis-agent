"""PreToolUse hook: guard risky Bash commands (live trading, force push, .env, protected files, secrets)."""
import os
import re
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common  # noqa: E402

DENY_PATHS = (
    "config/stage.yaml",
    "config/risk_limits.yaml",
    "config/promotion_criteria.yaml",
    ".claude/settings.json",
    ".claude/hooks",
)
WRITE_VERBS = (
    ">", "sed -i", "rm ", "mv ", "cp ", "tee ", "set-content", "out-file",
    "remove-item", "git checkout", "git restore",
)
LIVE_RE = re.compile(r"TRADING_MODE\s*=\s*[\"']?live", re.IGNORECASE)
FORCE_RE = re.compile(r"git\s+push\b[^;&|\n]*?\s(--force|-f)(?=\s|$)")
COMMIT_ALL_RE = re.compile(r"git\s+commit\b[^;&|\n]*(\s-[A-Za-z]*a[A-Za-z]*\b|\s--all\b)")
MAX_FILE_BYTES = 1024 * 1024


def _tokens(cmd):
    try:
        raw = shlex.split(cmd, posix=True)
    except ValueError:
        raw = cmd.split()
    out = []
    for tok in raw:
        tok = re.sub(r"[\"';|&()<>]", " ", tok)
        for part in re.split(r"[\s=:]+", tok):
            if part:
                out.append(part)
    return out


def _git(root, args):
    try:
        proc = subprocess.run(["git", "-c", "core.quotepath=false"] + args, cwd=root, capture_output=True, timeout=20)
        if proc.returncode != 0:
            return None
        return proc.stdout.decode("utf-8", errors="replace")
    except Exception:
        return None


def _scan_diff(text):
    """Return {file: set(pattern names)} for added lines in a unified diff."""
    hits = {}
    current = "(알 수 없음)"
    for line in text.splitlines():
        if line.startswith("+++ "):
            name = line[4:].strip()
            current = name[2:] if name.startswith("b/") else name
        elif line.startswith("+") and not line.startswith("+++"):
            for n in _common.find_secrets(line[1:]):
                hits.setdefault(current, set()).add(n)
    return hits


def _scan_untracked(root):
    hits = {}
    listing = _git(root, ["ls-files", "--others", "--exclude-standard", "-z"])
    if not listing:
        return hits
    for name in listing.split("\0"):
        if not name:
            continue
        path = os.path.join(root, name)
        try:
            if os.path.getsize(path) > MAX_FILE_BYTES:
                continue
            with open(path, "rb") as f:
                text = f.read().decode("utf-8")
        except Exception:
            continue
        for n in _common.find_secrets(text):
            hits.setdefault(name, set()).add(n)
    return hits


def _secret_check(cmd, root):
    hits = {}
    staged = _git(root, ["diff", "--cached", "-U0"])
    if staged:
        hits.update(_scan_diff(staged))
    has_add = re.search(r"git\s+add\b", cmd)
    if has_add or COMMIT_ALL_RE.search(cmd):
        unstaged = _git(root, ["diff", "-U0"])
        if unstaged:
            for k, v in _scan_diff(unstaged).items():
                hits.setdefault(k, set()).update(v)
    if has_add:
        for k, v in _scan_untracked(root).items():
            hits.setdefault(k, set()).update(v)
    return hits


def main() -> int:
    event = _common.read_event()
    tool_input = event.get("tool_input")
    if not isinstance(tool_input, dict) or event.get("tool_name") != "Bash":
        return 0
    cmd = tool_input.get("command")
    if not isinstance(cmd, str) or not cmd.strip():
        return 0
    root = _common.project_root(event)

    if "openapi.koreainvestment.com" in cmd.lower() or LIVE_RE.search(cmd):
        _common.emit_pre("deny", "실전 매매 경로는 Claude가 실행할 수 없습니다.")
        return 0

    if FORCE_RE.search(cmd) or "--no-verify" in cmd:
        _common.emit_pre("deny", "강제 푸시(--force/-f)와 --no-verify는 사용할 수 없습니다. "
                         "필요하면 --force-with-lease를 쓰고 hook은 우회하지 마세요.")
        return 0

    for tok in _tokens(cmd):
        if _common.is_env_file(tok):
            _common.emit_pre("deny", "`.env` 계열 파일은 비밀정보라 셸로 접근할 수 없습니다. "
                             "변수 이름은 `.env.example`을 보세요.")
            return 0

    norm = cmd.lower().replace("\\", "/")
    if any(p in norm for p in DENY_PATHS) and any(v in norm for v in WRITE_VERBS):
        _common.emit_pre("deny", "보호된 설정 파일(config/*.yaml, .claude/settings.json, .claude/hooks)은 "
                         "셸 명령으로 수정할 수 없습니다. 사람이 직접 변경하세요.")
        return 0

    if re.search(r"git\s+commit\b", cmd):
        hits = _secret_check(cmd, root)
        if hits:
            detail = "; ".join("%s (%s)" % (f, ", ".join(sorted(n))) for f, n in sorted(hits.items()))
            _common.emit_pre("deny", "커밋에 비밀정보로 보이는 값이 포함되어 있습니다: %s. "
                             "`.env`/GitHub Secrets로 옮긴 뒤 다시 시도하세요." % detail)
    return 0


if __name__ == "__main__":
    sys.exit(main())
