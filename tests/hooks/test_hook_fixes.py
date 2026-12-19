"""Final-review fixes outside guard_bash parsing: I1, I2, I4, M1-M5."""
import ast
import importlib.util
import sys

import pytest

from tests.hooks.conftest import REPO, decision

E = "." + "env"
HOOKS = REPO / ".claude" / "hooks"


def _load(name):
    spec = importlib.util.spec_from_file_location("hook_" + name, str(HOOKS / (name + ".py")))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(HOOKS))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(HOOKS))
    return mod


def write(path):
    return {"tool_name": "Write", "tool_input": {"file_path": path, "content": "x"}}


# ---- I1: NTFS alternate data streams --------------------------------------------------------------
@pytest.mark.parametrize("suffix", ["::$DATA", ":x", ":Zone.Identifier"])
def test_ads_suffix_denied(run_hook, fake_root, suffix):
    out = run_hook("guard_protected_files", write(str(fake_root / "config" / "stage.yaml") + suffix), fake_root)
    assert decision(out) == "deny"


def test_ads_on_hook_dir_denied(run_hook, fake_root):
    out = run_hook("guard_protected_files", write(str(fake_root / ".claude" / "hooks" / "x.py") + ":s"), fake_root)
    assert decision(out) == "deny"


def test_drive_letter_root_still_works():
    common = _load("_common")
    assert common.rel_path("C:/proj/config/stage.yaml::$DATA", "C:/proj") == "config/stage.yaml"
    assert common.rel_path("c:config/stage.yaml", "C:/proj") == "config/stage.yaml"
    assert common.covers_root("C:/", "C:/proj") and common.covers_root("C:/proj", "C:/proj")
    assert not common.covers_root("C:/proj/config", "C:/proj")


# ---- I2: settings.local.json is protected --------------------------------------------------------
def test_settings_local_denied(run_hook, fake_root):
    out = run_hook("guard_protected_files", write(str(fake_root / ".claude" / "settings.local.json")), fake_root)
    assert decision(out) == "deny"


# ---- I4: creating the kill switch with Write stays allowed ---------------------------------------
def test_write_kill_switch_allowed(run_hook, fake_root):
    assert run_hook("guard_protected_files", write(str(fake_root / "config" / "KILL_SWITCH")), fake_root) is None


# ---- M1: MultiEdit triggers the leakage tests ------------------------------------------------------
def test_multiedit_triggers_leakage_tests(run_hook, fake_root):
    p = fake_root / "tests" / "tchin" / "test_leakage.py"
    p.parent.mkdir(parents=True)
    p.write_text("def test_x():\n    assert 1 == 2, 'future leak'\n", encoding="utf-8")
    ev = {"hook_event_name": "PostToolUse", "tool_name": "MultiEdit",
          "tool_input": {"file_path": str(fake_root / "tchin" / "data" / "f.py"), "edits": []}}
    out = run_hook("run_leakage_tests", ev, fake_root)
    assert out and out["decision"] == "block"


# ---- M2: env templates readable, .envrc is an env file --------------------------------------------
@pytest.mark.parametrize("name", [E + ".example", E + ".sample", E + ".template", E + ".dist"])
def test_env_templates_readable(run_hook, fake_root, name):
    ev = {"tool_name": "Read", "tool_input": {"file_path": str(fake_root / name)}}
    assert run_hook("guard_secrets", ev, fake_root) is None


@pytest.mark.parametrize("name", [E + "rc", E + ".local", "prod" + E, E + "::$DATA"])
def test_env_files_denied(run_hook, fake_root, name):
    ev = {"tool_name": "Read", "tool_input": {"file_path": str(fake_root / name)}}
    assert decision(run_hook("guard_secrets", ev, fake_root)) == "deny"


# ---- M3: Grep glob parameter -----------------------------------------------------------------------
def grep(glob):
    return {"tool_name": "Grep", "tool_input": {"pattern": "KEY", "path": ".", "glob": glob}}


@pytest.mark.parametrize("glob", [E, E + "*", "*" + E, "**/" + E + ".local", "{*.py," + E + "}", "*" + E + "*"])
def test_grep_glob_env_denied(run_hook, fake_root, glob):
    assert decision(run_hook("guard_secrets", grep(glob), fake_root)) == "deny", glob


@pytest.mark.parametrize("glob", [".e*", ".[e]nv", "**/.e*"])
def test_grep_dot_glob_asks(run_hook, fake_root, glob):
    assert decision(run_hook("guard_secrets", grep(glob), fake_root)) == "ask", glob


@pytest.mark.parametrize("glob", ["*.py", "*", "**/*.md", E + ".example", "*" + E + ".example", None, ""])
def test_grep_glob_allowed(run_hook, fake_root, glob):
    assert run_hook("guard_secrets", grep(glob), fake_root) is None, glob


# ---- M4: postgres regex case, diff header parsing --------------------------------------------------
def _pg(scheme):
    return scheme + "://postgres.abc:" + "s3cret" + "Pw0308@db." + "supabase.com:6543/postgres"


def test_uppercase_postgres_url_detected(run_hook, fake_root):
    ev = {"tool_name": "Write", "tool_input": {"file_path": str(fake_root / "a.py"), "content": _pg("POSTGRESQL")}}
    assert decision(run_hook("guard_secrets", ev, fake_root)) == "deny"


def test_scan_diff_plus_plus_line_is_content():
    gb = _load("guard_bash")
    diff = "\n".join([
        "diff --git a/a.py b/a.py", "index 1..2 100644", "--- a/a.py", "+++ b/a.py", "@@ -1 +1,2 @@",
        "-old", "+++ " + _pg("postgresql"),
    ])
    assert gb._scan_diff(diff) == {"a.py": {"postgres_url_with_password"}}


def test_scan_diff_removed_dashes_then_added_plus():
    gb = _load("guard_bash")
    diff = "\n".join([
        "diff --git a/a.py b/a.py", "--- a/a.py", "+++ b/a.py", "@@ -1 +1 @@",
        "--- old comment", "+++ " + _pg("postgresql"),
    ])
    assert gb._scan_diff(diff) == {"a.py": {"postgres_url_with_password"}}


def test_scan_diff_new_file_header():
    gb = _load("guard_bash")
    diff = "\n".join(["diff --git a/n.py b/n.py", "new file mode 100644", "--- /dev/null", "+++ b/n.py",
                      "@@ -0,0 +1 @@", "+u = '" + _pg("postgresql") + "'"])
    assert set(gb._scan_diff(diff)) == {"n.py"}


# ---- M5: hooks run on the system Python 3.8 ---------------------------------------------------------
@pytest.mark.parametrize("path", sorted(HOOKS.glob("*.py")), ids=lambda p: p.name)
def test_hooks_parse_as_python38(path):
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 8))
