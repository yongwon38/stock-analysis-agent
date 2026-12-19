import pytest
from tests.hooks.conftest import decision

def edit(path):
    return {"hook_event_name": "PreToolUse", "tool_name": "Edit",
            "tool_input": {"file_path": path, "old_string": "a", "new_string": "b"}}

@pytest.mark.parametrize("rel", ["config/stage.yaml", "config/risk_limits.yaml",
    "config/promotion_criteria.yaml", ".claude/settings.json", ".claude/hooks/guard_bash.py"])
def test_deny_paths(run_hook, fake_root, rel):
    out = run_hook("guard_protected_files", edit(str(fake_root / rel)), fake_root)
    assert decision(out) == "deny"
    assert "사용자가 직접 수정" in out["hookSpecificOutput"]["permissionDecisionReason"]

@pytest.mark.parametrize("rel", ["trading/broker/live_broker.py", "trading/risk/limits.py"])
def test_ask_paths(run_hook, fake_root, rel):
    assert decision(run_hook("guard_protected_files", edit(str(fake_root / rel)), fake_root)) == "ask"

@pytest.mark.parametrize("rel", ["trading/broker/paper_broker.py", "config/settings.py", "tchin/model/heads.py"])
def test_other_paths_allowed(run_hook, fake_root, rel):
    assert run_hook("guard_protected_files", edit(str(fake_root / rel)), fake_root) is None

def test_windows_style_path_is_denied(run_hook, fake_root):
    path = str(fake_root).replace("/", "\\") + "\\Config\\Stage.yaml"
    assert decision(run_hook("guard_protected_files", edit(path), fake_root)) == "deny"

def test_outside_project_allowed(run_hook, fake_root, tmp_path_factory):
    other = tmp_path_factory.mktemp("elsewhere") / "config" / "stage.yaml"
    assert run_hook("guard_protected_files", edit(str(other)), fake_root) is None

def test_relative_path_resolved(run_hook, fake_root):
    assert decision(run_hook("guard_protected_files", edit("config/stage.yaml"), fake_root)) == "deny"

def test_write_and_notebook_tools_checked(run_hook, fake_root):
    ev = {"tool_name": "Write", "tool_input": {"file_path": str(fake_root / "config/stage.yaml"), "content": "x"}}
    assert decision(run_hook("guard_protected_files", ev, fake_root)) == "deny"
    ev = {"tool_name": "NotebookEdit", "tool_input": {"notebook_path": str(fake_root / ".claude/hooks/x.ipynb")}}
    assert decision(run_hook("guard_protected_files", ev, fake_root)) == "deny"

def test_garbage_input_is_ignored(run_hook, fake_root):
    assert run_hook("guard_protected_files", {}, fake_root) is None
