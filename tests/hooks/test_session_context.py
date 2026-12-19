import json


def ctx(run_hook, root):
    return run_hook("session_context", {"hook_event_name": "SessionStart"}, root)["hookSpecificOutput"]["additionalContext"]


def test_stage_and_defaults(run_hook, fake_root):
    (fake_root / "config").mkdir()
    (fake_root / "config/stage.yaml").write_text("stage: S2\n", encoding="utf-8")
    text = ctx(run_hook, fake_root)
    assert "S2 (모의투자)" in text and "[킬스위치] 해제" in text and "기록 없음" in text


def test_kill_switch_and_last_run(run_hook, fake_root):
    (fake_root / "config").mkdir()
    (fake_root / "config/stage.yaml").write_text("stage: S0\n", encoding="utf-8")
    (fake_root / "config/KILL_SWITCH").write_text("", encoding="utf-8")
    (fake_root / "data/local").mkdir(parents=True)
    (fake_root / "data/local/last_pipeline_run.json").write_text(
        json.dumps({"finished_at": "2026-12-19T18:40", "status": "success"}), encoding="utf-8")
    text = ctx(run_hook, fake_root)
    assert "작동 중" in text and "2026-12-19T18:40" in text and "success" in text


def test_missing_stage_file(run_hook, fake_root):
    assert "알 수 없음" in ctx(run_hook, fake_root)
