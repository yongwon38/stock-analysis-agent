"""SessionStart hook: inject project stage, kill-switch state, last pipeline run."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common  # noqa: E402

STAGE_NAMES = {"S0": "연구", "S1": "백테스트", "S2": "모의투자", "S3": "실계좌 소액", "S4": "실계좌 운영"}
STAGE_RE = re.compile(r"^stage:\s*(S[0-4])\s*$", re.MULTILINE)


def _stage_line(root: str) -> str:
    try:
        with open(os.path.join(root, "config", "stage.yaml"), encoding="utf-8") as f:
            m = STAGE_RE.search(f.read())
    except (OSError, UnicodeDecodeError):
        m = None
    if not m:
        return "[프로젝트 단계] 알 수 없음 — config/stage.yaml 확인 필요"
    s = m.group(1)
    return "[프로젝트 단계] %s (%s) — 단계 상향은 사용자만. 확인: config/stage.yaml" % (s, STAGE_NAMES[s])


def _last_run(root: str) -> str:
    try:
        with open(os.path.join(root, "data", "local", "last_pipeline_run.json"), encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, dict):
            raise ValueError("not an object")
    except (OSError, ValueError, UnicodeDecodeError):
        return "[최근 파이프라인] 기록 없음"
    return "[최근 파이프라인] %s (%s)" % (obj.get("finished_at", "?"), obj.get("status", "?"))


def main() -> int:
    event = _common.read_event()
    if not event:
        return 0
    root = _common.project_root(event)
    kill = os.path.exists(os.path.join(root, "config", "KILL_SWITCH"))
    lines = [
        _stage_line(root),
        "[킬스위치] " + ("작동 중 (매매 정지)" if kill else "해제"),
        _last_run(root),
    ]
    _common.emit_session_context("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
