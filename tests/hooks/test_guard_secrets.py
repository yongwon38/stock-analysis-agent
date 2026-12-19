import pytest
from tests.hooks.conftest import decision

REAL_URL = "postgresql://postgres.abcdefghij:s3cretPw0308@aws-1-ap-southeast-1.pooler.supabase.com:6543/postgres"

def test_read_env_denied(run_hook, fake_root):
    for name in (".env", ".env.local", "prod.env"):
        ev = {"tool_name": "Read", "tool_input": {"file_path": str(fake_root / name)}}
        assert decision(run_hook("guard_secrets", ev, fake_root)) == "deny", name

def test_env_example_readable(run_hook, fake_root):
    ev = {"tool_name": "Read", "tool_input": {"file_path": str(fake_root / ".env.example")}}
    assert run_hook("guard_secrets", ev, fake_root) is None

def test_grep_on_env_denied(run_hook, fake_root):
    ev = {"tool_name": "Grep", "tool_input": {"pattern": "KEY", "path": str(fake_root / ".env")}}
    assert decision(run_hook("guard_secrets", ev, fake_root)) == "deny"

@pytest.mark.parametrize("payload", [REAL_URL, "sk-ant-api03-" + "x" * 40,
    "AKIA" + "A" * 16, "-----BEGIN PRIVATE KEY-----", "eyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0.sig",
    'KIS_APP_SECRET="' + "Ab1+" * 10 + '"'])
def test_write_with_secret_denied(run_hook, fake_root, payload):
    ev = {"tool_name": "Write", "tool_input": {"file_path": str(fake_root / "nb.py"), "content": f"x = '{payload}'"}}
    out = run_hook("guard_secrets", ev, fake_root)
    assert decision(out) == "deny"
    assert payload not in out["hookSpecificOutput"]["permissionDecisionReason"]  # 사유에 비밀 원문 노출 금지

def test_edit_and_notebook_content_scanned(run_hook, fake_root):
    ev = {"tool_name": "Edit", "tool_input": {"file_path": str(fake_root / "a.py"), "old_string": "a", "new_string": REAL_URL}}
    assert decision(run_hook("guard_secrets", ev, fake_root)) == "deny"
    ev = {"tool_name": "NotebookEdit", "tool_input": {"notebook_path": str(fake_root / "a.ipynb"), "new_source": REAL_URL}}
    assert decision(run_hook("guard_secrets", ev, fake_root)) == "deny"

def test_placeholder_urls_allowed(run_hook, fake_root):
    for url in ("postgresql://postgres:YOUR_PASSWORD@YOUR_HOST:6543/postgres",
                "postgresql://user:pass@example.com:5432/postgres",
                "postgresql://app:pw@localhost:5432/db"):
        ev = {"tool_name": "Write", "tool_input": {"file_path": str(fake_root / "a.py"), "content": url}}
        assert run_hook("guard_secrets", ev, fake_root) is None, url

def test_multiedit_and_env_variants(run_hook, fake_root):
    ev = {"tool_name": "MultiEdit", "tool_input": {"file_path": str(fake_root / "a.py"),
          "edits": [{"old_string": "a", "new_string": "b"}, {"old_string": "c", "new_string": REAL_URL}]}}
    assert decision(run_hook("guard_secrets", ev, fake_root)) == "deny"
    for name in (".env.", ".ENV"):
        ev = {"tool_name": "Read", "tool_input": {"file_path": str(fake_root / name)}}
        assert decision(run_hook("guard_secrets", ev, fake_root)) == "deny", name

def test_malformed_input_allowed(run_hook, fake_root):
    assert run_hook("guard_secrets", {"tool_name": "Write", "tool_input": "x"}, fake_root) is None
    assert run_hook("guard_secrets", {"tool_name": "Write"}, fake_root) is None

def test_pass_prefixed_real_passwords_denied(run_hook, fake_root):
    for url in ("postgresql://postgres.abc:passw0rd123@db.supabase.com:6543/postgres",
                "postgresql://u:password1@db.example.org:5432/x"):
        ev = {"tool_name": "Write", "tool_input": {"file_path": str(fake_root / "a.py"), "content": url}}
        assert decision(run_hook("guard_secrets", ev, fake_root)) == "deny", url

def test_angle_bracket_password_allowed(run_hook, fake_root):
    ev = {"tool_name": "Write", "tool_input": {"file_path": str(fake_root / "a.py"),
          "content": "postgresql://u:<password>@db.supabase.com:5432/x"}}
    assert run_hook("guard_secrets", ev, fake_root) is None

def test_templated_urls_allowed(run_hook, fake_root):
    for url in ('f"postgresql://{user}:{password}@{host}:5432/db"',
                "postgresql://u:${PW}@${HOST}/db",
                "postgresql://u:%s@%s/db",
                "postgresql://u:%(pw)s@%(host)s/db"):
        ev = {"tool_name": "Write", "tool_input": {"file_path": str(fake_root / "a.py"), "content": url}}
        assert run_hook("guard_secrets", ev, fake_root) is None, url

def test_percent_encoded_real_password_denied(run_hook, fake_root):
    ev = {"tool_name": "Write", "tool_input": {"file_path": str(fake_root / "a.py"),
          "content": "postgresql://u:%40realpw@db.supabase.com/x"}}
    assert decision(run_hook("guard_secrets", ev, fake_root)) == "deny"

def test_partial_template_real_passwords_denied(run_hook, fake_root):
    for pw in ("$ecretPw", "$ecret", "%sSecret123", "{Pw2026}x", "<pw"):
        ev = {"tool_name": "Write", "tool_input": {"file_path": str(fake_root / "a.py"),
              "content": "postgresql://u:%s@db.supabase.com/x" % pw}}
        assert decision(run_hook("guard_secrets", ev, fake_root)) == "deny", pw

def test_shell_var_password_allowed(run_hook, fake_root):
    ev = {"tool_name": "Write", "tool_input": {"file_path": str(fake_root / "a.py"),
          "content": "postgresql://u:$DB_PW@db.supabase.com/x"}}
    assert run_hook("guard_secrets", ev, fake_root) is None
