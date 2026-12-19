def post(path):
    return {"hook_event_name": "PostToolUse", "tool_name": "Edit", "tool_input": {"file_path": path}}


def write_test(root, body):
    p = root / "tests/test_leakage.py"
    p.parent.mkdir(parents=True)
    p.write_text(body, encoding="utf-8")


def test_untriggered_path_does_nothing(run_hook, fake_root):
    write_test(fake_root, "def test_x():\n    assert False\n")
    assert run_hook("run_leakage_tests", post(str(fake_root / "app/page.jsx")), fake_root) is None


def test_no_tests_present_does_nothing(run_hook, fake_root):
    assert run_hook("run_leakage_tests", post(str(fake_root / "src/tchin/data/features.py")), fake_root) is None


def test_failing_leakage_test_blocks(run_hook, fake_root):
    write_test(fake_root, "def test_x():\n    assert 1 == 2, 'future leak'\n")
    out = run_hook("run_leakage_tests", post(str(fake_root / "src/tchin/data/features.py")), fake_root)
    assert out["decision"] == "block" and "누수" in out["reason"]


def test_passing_leakage_test_silent(run_hook, fake_root):
    write_test(fake_root, "def test_x():\n    assert True\n")
    assert run_hook("run_leakage_tests", post(str(fake_root / "services/data_gateway/x.py")), fake_root) is None
