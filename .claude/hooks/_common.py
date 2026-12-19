"""Shared helpers for Claude Code hooks (Python 3.8, stdlib only)."""
import json
import os
import re
import sys
from typing import List, Optional, Tuple

DENY_EXACT = (
    "config/stage.yaml",
    "config/risk_limits.yaml",
    "config/promotion_criteria.yaml",
    ".claude/settings.json",
    ".claude/settings.local.json",
)
DENY_PREFIX = (".claude/hooks/",)
ASK_PREFIX = ("trading/risk/",)
ASK_BROKER_DIR = "trading/broker/"


def read_event() -> dict:
    try:
        data = sys.stdin.buffer.read().decode("utf-8")
        obj = json.loads(data)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def project_root(event: dict) -> str:
    return os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or os.getcwd()


def _prefix(p: str) -> str:
    p = p.replace("\\", "/").lower()
    for pre in ("//?/", "//./"):
        if p.startswith(pre):
            p = p[len(pre):]
            break
    return p


def _gitbash_to_drive(p: str) -> str:
    m = re.match(r"^/([a-z])(/.*)?$", p)
    if m:
        return m.group(1) + ":" + (m.group(2) or "/")
    return p


def _segments(p: str) -> List[str]:
    parts = []  # type: List[str]
    for i, seg in enumerate(p.split("/")):
        if ":" in seg and not (i == 0 and re.match(r"^[a-z]:$", seg)):
            seg = seg.split(":", 1)[0]  # NTFS alternate data stream: stage.yaml::$DATA, stage.yaml:x
        if seg not in (".", ".."):
            seg = seg.rstrip(" .")
        if seg == "" or seg == ".":
            continue
        if seg == "..":
            if parts:
                parts.pop()
        else:
            parts.append(seg)
    return parts


def _resolve(path: str, root: str) -> Optional[Tuple[List[str], List[str]]]:
    """Return (path segments, root segments), both absolute and normalized, or None."""
    if not path or not root:
        return None
    r = _prefix(root)
    if re.match(r"^/[a-z](/|$)", r):
        r = _gitbash_to_drive(r)
    p = _prefix(path)
    r_drive = r[0] if re.match(r"^[a-z]:", r) else ""
    if r_drive and re.match(r"^/[a-z](/|$)", p):
        p = _gitbash_to_drive(p)
    m = re.match(r"^([a-z]):([^/].*)?$", p)
    if m:  # drive-relative: resolve against root when drive matches
        if m.group(1) != r_drive:
            return None
        p = r + "/" + (m.group(2) or "")
    elif not (p.startswith("/") or re.match(r"^[a-z]:/", p)):
        p = r + "/" + p
    return _segments(p), _segments(r)


def rel_path(path: str, root: str) -> Optional[str]:
    res = _resolve(path, root)
    if res is None:
        return None
    pp, rp = res
    if pp[:len(rp)] != rp or len(pp) <= len(rp):
        return None
    return "/".join(pp[len(rp):])


def covers_root(path: str, root: str) -> bool:
    """True when path resolves to the project root itself or one of its ancestors."""
    res = _resolve(path, root)
    if res is None:
        return False
    pp, rp = res
    return len(pp) <= len(rp) and rp[:len(pp)] == pp


def protection_level(rel: str) -> Optional[str]:
    if rel in DENY_EXACT or any(rel.startswith(x) for x in DENY_PREFIX):
        return "deny"
    if any(rel.startswith(x) for x in ASK_PREFIX):
        return "ask"
    if rel.startswith(ASK_BROKER_DIR) and "/" not in rel[len(ASK_BROKER_DIR):] \
            and rel[len(ASK_BROKER_DIR):].startswith("live") and rel.endswith(".py"):
        return "ask"
    return None


def _write(obj: dict) -> None:
    sys.stdout.buffer.write(json.dumps(obj, ensure_ascii=False).encode("utf-8"))
    sys.stdout.buffer.flush()


def emit_pre(decision: str, reason: str) -> None:
    _write({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                   "permissionDecision": decision,
                                   "permissionDecisionReason": reason}})


def emit_post_block(reason: str) -> None:
    _write({"decision": "block", "reason": reason})


def emit_session_context(text: str) -> None:
    _write({"hookSpecificOutput": {"hookEventName": "SessionStart",
                                   "additionalContext": text}})


# ---- secrets ---------------------------------------------------------------

# committed templates that hold variable names only (never secrets)
ENV_TEMPLATES = (".env.example", ".env.sample", ".env.template", ".env.dist")


def is_env_file(path: str) -> bool:
    if not isinstance(path, str) or not path:
        return False
    base = path.replace("\\", "/").rstrip("/").split("/")[-1]
    if re.match(r"^[A-Za-z]:", base):  # drive-relative form c:.env
        base = base[2:]
    base = base.split(":", 1)[0] if ":" in base else base  # NTFS stream suffix (.env::$DATA)
    base = base.rstrip(" .").lower()
    if base in ENV_TEMPLATES:
        return False
    return base in (".env", ".envrc") or base.startswith(".env.") or base.endswith(".env")


_PG_RE = re.compile(r"postgres(?:ql)?(?:\+\w+)?://[^:\s/@]+:([^@\s]+)@([^\s/:'\"]+)", re.I)
_PG_PLACEHOLDER_PW = ("your_password", "pass", "password", "***")
# templated passwords: ${PW} $PW {password} {} %s %(pw)s <password>
_PG_TEMPLATE_PW = re.compile(
    r"(?:\$\{\w+\}|\$[A-Z_][A-Z0-9_]*|\{\w*\}|%s|%\(\w+\)s|<.*>)\Z")
_PG_PLACEHOLDER_HOST = ("example.com", "localhost", "127.0.0.1", "your_host")

_SECRET_PATTERNS = (
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}")),
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.")),
    ("kis_app_credential",
     re.compile(r"(?i)app_?(?:key|secret)[\"']?\s*[=:]\s*[\"']?[A-Za-z0-9+/=]{30,}")),
)


def _has_real_postgres_url(text: str) -> bool:
    for m in _PG_RE.finditer(text):
        pw, host = m.group(1).lower(), m.group(2).lower()
        if pw in _PG_PLACEHOLDER_PW or _PG_TEMPLATE_PW.match(m.group(1)) \
                or host in _PG_PLACEHOLDER_HOST:
            continue
        return True
    return False


def find_secrets(text: str) -> List[str]:
    found = []  # type: List[str]
    if not isinstance(text, str) or not text:
        return found
    if _has_real_postgres_url(text):
        found.append("postgres_url_with_password")
    for name, rx in _SECRET_PATTERNS:
        if rx.search(text):
            found.append(name)
    return found
