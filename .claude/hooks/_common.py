"""Shared helpers for Claude Code hooks (Python 3.8, stdlib only)."""
import json
import os
import sys
from typing import Optional

DENY_EXACT = (
    "config/stage.yaml",
    "config/risk_limits.yaml",
    "config/promotion_criteria.yaml",
    ".claude/settings.json",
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
    return os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or ""


def _norm(path: str) -> str:
    p = path.replace("\\", "/").lower()
    while "//" in p:
        p = p.replace("//", "/")
    return p


def rel_path(path: str, root: str) -> Optional[str]:
    if not path or not root:
        return None
    r = _norm(root).rstrip("/")
    p = _norm(path)
    is_abs = p.startswith("/") or (len(p) > 1 and p[1] == ":")
    if not is_abs:
        p = r + "/" + p
    parts = []
    for seg in p.split("/"):
        if seg == "..":
            if parts:
                parts.pop()
        elif seg != ".":
            parts.append(seg)
    p = "/".join(parts)
    r_parts = []
    for seg in r.split("/"):
        if seg == "..":
            if r_parts:
                r_parts.pop()
        elif seg != ".":
            r_parts.append(seg)
    r = "/".join(r_parts)
    if p == r or not p.startswith(r + "/"):
        return None
    return p[len(r) + 1:]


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
