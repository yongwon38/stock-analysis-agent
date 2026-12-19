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

@pytest.mark.parametrize("rel", ["trading/broker/paper_broker.py", "config/settings.py", "src/tchin/model/heads.py"])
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


def _fwd(root):
    return str(root).replace("\\", "/")


def _forms(root):
    r = _fwd(root)
    drive = r[0].lower() if len(r) > 1 and r[1] == ":" else ""
    out = {
        "trailing_dot": r + "/config/stage.yaml.",
        "trailing_space": r + "/config/stage.yaml ",
        "dir_trailing_dot": r + "/.claude/hooks./x.py",
        "dot_slash": "./config/stage.yaml",
        "double_slash": r + "//config//stage.yaml",
        "traversal": r + "/trading/../config/stage.yaml",
        "upper": r.upper() + "/CONFIG/STAGE.YAML",
    }
    if drive:
        out["extended_prefix"] = "\\\\?\\" + str(root) + "\\config\\stage.yaml"
        out["gitbash"] = "/" + drive + r[2:] + "/config/stage.yaml"
        out["drive_relative"] = drive + ":config/stage.yaml"
    return out


@pytest.mark.parametrize("form", ["trailing_dot", "trailing_space", "dir_trailing_dot", "dot_slash",
    "double_slash", "traversal", "upper", "extended_prefix", "gitbash", "drive_relative"])
def test_bypass_forms_denied(run_hook, fake_root, form):
    forms = _forms(fake_root)
    if form not in forms:
        pytest.skip("not applicable")
    assert decision(run_hook("guard_protected_files", edit(forms[form]), fake_root)) == "deny"


def test_gitbash_root_form(run_hook, fake_root):
    r = _fwd(fake_root)
    if len(r) < 2 or r[1] != ":":
        pytest.skip("windows only")
    root = "/" + r[0].lower() + r[2:]
    ev = edit(str(fake_root / "config/stage.yaml"))
    out = run_hook("guard_protected_files", ev, fake_root)
    assert decision(out) == "deny"
    import os, subprocess, sys, json
    from tests.hooks.conftest import REPO
    env = dict(os.environ, CLAUDE_PROJECT_DIR=root, PYTHONUTF8="1")
    p = subprocess.run([sys.executable, str(REPO / ".claude/hooks/guard_protected_files.py")],
                       input=json.dumps(ev).encode(), stdout=subprocess.PIPE, env=env)
    assert json.loads(p.stdout.decode("utf-8"))["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_root_with_trailing_slash(run_hook, fake_root):
    import os, subprocess, sys, json
    from tests.hooks.conftest import REPO
    env = dict(os.environ, CLAUDE_PROJECT_DIR=str(fake_root) + "/", PYTHONUTF8="1")
    p = subprocess.run([sys.executable, str(REPO / ".claude/hooks/guard_protected_files.py")],
                       input=json.dumps(edit("config/stage.yaml")).encode(), stdout=subprocess.PIPE, env=env)
    assert json.loads(p.stdout.decode("utf-8"))["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_root_prefix_collision_allowed(run_hook, fake_root):
    sibling = _fwd(fake_root) + "x/config/stage.yaml"
    assert run_hook("guard_protected_files", edit(sibling), fake_root) is None


@pytest.mark.parametrize("rel", [".claude/hooksx/a.py", "trading/riskless.py",
    "trading/broker/sub/live_x.py", "trading/broker/notlive.py", "config/stage.yaml.bak"])
def test_lookalikes_allowed(run_hook, fake_root, rel):
    assert run_hook("guard_protected_files", edit(str(fake_root / rel)), fake_root) is None


def test_uppercase_live_is_ask(run_hook, fake_root):
    assert decision(run_hook("guard_protected_files", edit(str(fake_root / "trading/broker/LIVE_X.py")), fake_root)) == "ask"


def test_ask_relative_path(run_hook, fake_root):
    assert decision(run_hook("guard_protected_files", edit("trading/risk/limits.py"), fake_root)) == "ask"


def test_deny_reason_contains_rel(run_hook, fake_root):
    out = run_hook("guard_protected_files", edit(str(fake_root / "Config/Stage.yaml")), fake_root)
    assert "config/stage.yaml" in out["hookSpecificOutput"]["permissionDecisionReason"]


def test_no_root_falls_back_to_cwd(run_hook, fake_root):
    out = run_hook("guard_protected_files", edit("config/stage.yaml"), fake_root, env_root=False)
    assert decision(out) == "deny"
