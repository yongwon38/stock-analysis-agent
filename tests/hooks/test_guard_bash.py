import subprocess

import pytest

from tests.hooks.conftest import decision

SECRET = "postgresql://postgres.abc:s3cretPw0308@db.supabase.com:6543/postgres"


@pytest.fixture
def git_root(fake_root):
    subprocess.run(["git", "init", "-q"], cwd=fake_root, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=fake_root, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=fake_root, check=True)
    return fake_root


def bash(cmd):
    return {"tool_name": "Bash", "tool_input": {"command": cmd}}


@pytest.mark.parametrize("cmd", [
    "curl https://openapi.koreainvestment.com:9443/uapi/trading/order",
    "TRADING_MODE=live python -m trading.run",
    "export TRADING_MODE='live'",
    "git push --force origin master", "git push -f origin master",
    "git commit --no-verify -m x",
    "cat .env", "Get-Content .env.local", "grep KEY prod.env",
    "echo S3 > config/stage.yaml", "sed -i 's/S0/S3/' config/stage.yaml",
    "rm .claude/hooks/guard_bash.py", "git checkout -- config/risk_limits.yaml",
])
def test_denied_commands(run_hook, fake_root, cmd):
    assert decision(run_hook("guard_bash", bash(cmd), fake_root)) == "deny", cmd


@pytest.mark.parametrize("cmd", [
    "curl https://openapivts.koreainvestment.com:29443/uapi/x",
    "git push --force-with-lease origin feat", "cat config/stage.yaml",
    "git diff config/risk_limits.yaml", "TRADING_MODE=paper python -m trading.run", "ls -la",
])
def test_allowed_commands(run_hook, fake_root, cmd):
    assert run_hook("guard_bash", bash(cmd), fake_root) is None, cmd


def test_cat_env_example_allowed(run_hook, fake_root):
    assert run_hook("guard_bash", bash("cat .env.example"), fake_root) is None


def test_commit_with_staged_secret_denied(run_hook, git_root):
    (git_root / "nb.py").write_text(f"u = '{SECRET}'\n", encoding="utf-8")
    subprocess.run(["git", "add", "nb.py"], cwd=git_root, check=True)
    out = run_hook("guard_bash", bash("git commit -m x"), git_root)
    assert decision(out) == "deny"
    assert "nb.py" in out["hookSpecificOutput"]["permissionDecisionReason"]
    assert "s3cretPw0308" not in out["hookSpecificOutput"]["permissionDecisionReason"]


def test_add_and_commit_scans_untracked(run_hook, git_root):
    (git_root / "new.py").write_text(f"u = '{SECRET}'\n", encoding="utf-8")
    assert decision(run_hook("guard_bash", bash("git add -A && git commit -m x"), git_root)) == "deny"


def test_clean_commit_allowed(run_hook, git_root):
    (git_root / "ok.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "ok.py"], cwd=git_root, check=True)
    assert run_hook("guard_bash", bash("git commit -m x"), git_root) is None


def _tracked_with_secret(git_root):
    f = git_root / "t.py"
    f.write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "t.py"], cwd=git_root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=git_root, check=True)
    f.write_text(f"x = 1\nu = '{SECRET}'\n", encoding="utf-8")


@pytest.mark.parametrize("cmd", ["git commit -am x", "git commit --all -m x", "git commit -a -m x"])
def test_commit_all_scans_unstaged_tracked(run_hook, git_root, cmd):
    _tracked_with_secret(git_root)
    assert decision(run_hook("guard_bash", bash(cmd), git_root)) == "deny"


def test_commit_without_a_ignores_unstaged(run_hook, git_root):
    _tracked_with_secret(git_root)
    assert run_hook("guard_bash", bash("git commit -m x"), git_root) is None


def test_korean_untracked_filename(run_hook, git_root):
    (git_root / "예시_노트북.py").write_text(f"u = '{SECRET}'\n", encoding="utf-8")
    out = run_hook("guard_bash", bash("git add -A && git commit -m x"), git_root)
    assert decision(out) == "deny"
    assert "예시_노트북.py" in out["hookSpecificOutput"]["permissionDecisionReason"]
