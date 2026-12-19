"""Shared helpers for Claude Code hooks (Python 3.8, stdlib only)."""
import json
import os
import re
import sys
from typing import List, Optional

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
    for seg in p.split("/"):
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


def rel_path(path: str, root: str) -> Optional[str]:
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
    pp = _segments(p)
    rp = _segments(r)
    if pp[:len(rp)] != rp or len(pp) <= len(rp):
        return None
    return "/".join(pp[len(rp):])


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
