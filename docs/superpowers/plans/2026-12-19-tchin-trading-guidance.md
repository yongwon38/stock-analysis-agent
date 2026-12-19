# T-CHIN 예측·자동매매 지침 체계 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** T-CHIN 예측·자동매매 프로젝트를 위한 Claude Code 지침 체계(CLAUDE.md 계층, skills 5, hooks 5, subagents 4, 단계·한도 설정 파일)를 만든다.

**Architecture:** 규칙은 세 층으로 나뉜다. 글로 된 지침(CLAUDE.md, skills, agents), 코드로 강제되는 hook(`.claude/hooks/*.py`, 표준 라이브러리만), 사용자만 수정하는 설정(`config/*.yaml`). hook은 stdin JSON을 받아 Claude Code hook 출력 JSON을 내는 독립 스크립트이고, `tests/hooks/`에서 subprocess로 실제 실행해 검증한다. `.claude/settings.json` 등록은 마지막 작업이다(등록 즉시 보호 대상이 됨).

**Tech Stack:** Python 3.8 호환 표준 라이브러리(hook), pytest, PyYAML(설정 파일 테스트), Markdown.

**Spec:** `docs/superpowers/specs/2026-12-19-tchin-trading-guidance-design.md`

## Global Constraints

- hook 스크립트는 **Python 3.8 호환 + 표준 라이브러리만** (시스템 `python`이 3.8.10). `match`, `X | Y` 타입, `str.removeprefix` 금지.
- hook은 경로를 하드코딩하지 않는다. 프로젝트 루트 = 환경변수 `CLAUDE_PROJECT_DIR`, 없으면 stdin의 `cwd`.
- hook 실행 명령은 `PYTHONUTF8=1 python "$CLAUDE_PROJECT_DIR/.claude/hooks/<name>.py"`.
- hook 차단·확인 메시지는 한국어.
- 경로 비교는 루트 기준 상대경로, `/` 구분자, 소문자로 정규화해서 한다(Windows 대소문자 무시).
- 테스트에서 실제 증권사·DB API 호출 금지.
- 루트 `CLAUDE.md`는 150줄 이내.
- 의존성 설치는 `uv sync --all-extras --no-install-project` (editable 설치 금지, 한글 경로 cp949 문제).
- 테스트 실행: `PYTHONPATH=. .venv/Scripts/python.exe -m pytest <경로> -q -p no:cacheprovider` (Linux는 `.venv/bin/python`).
- 커밋 메시지 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

**보호 경로 (spec §7.6, 모든 hook이 공유):**
- DENY: `config/stage.yaml`, `config/risk_limits.yaml`, `config/promotion_criteria.yaml`, `.claude/settings.json`, `.claude/hooks/` 아래 전부
- ASK: `trading/broker/live*.py`, `trading/risk/` 아래 전부

**Hook 출력 형식 (Claude Code):**
- PreToolUse 결정: stdout `{"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny"|"ask", "permissionDecisionReason": "<한국어>"}}`, exit 0. 허용이면 아무것도 출력하지 않고 exit 0.
- PostToolUse 피드백: stdout `{"decision": "block", "reason": "<한국어>"}`, exit 0.
- SessionStart: stdout `{"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "<문자열>"}}`.
- 입력 JSON 파싱 실패 시: 아무것도 출력하지 않고 exit 0 (hook 오류로 작업을 막지 않음).

## Review Focus

1. **Windows 역슬래시·대소문자 경로** (`C:\...\Config\Stage.yaml`) — 보호 판정이 `/`·소문자 경로와 같아야 한다. → Task 2 `test_windows_style_path_is_denied`.
2. **프로젝트 밖 경로·상대경로** (`file_path`가 루트 밖이거나 상대경로) — 밖이면 허용, 상대경로는 루트 기준으로 판정. → Task 2 `test_outside_project_allowed`, `test_relative_path_resolved`.
3. **자리표시자 DB URL** (`.env.example`의 `postgresql://postgres:YOUR_PASSWORD@YOUR_HOST`, 테스트의 `user:pass@example.com`) — 비밀로 오탐하면 일상 작업이 막힌다. → Task 3 `test_placeholder_urls_allowed`.
4. **`git add -A && git commit` 한 줄 명령** — 커밋 시점엔 아직 staged가 아니므로 미추적·미스테이징 파일도 검사해야 한다. → Task 4 `test_add_and_commit_scans_untracked`.
5. **`.env.example` 접근** — `.env` 차단 규칙이 예시 파일을 막으면 안 된다. → Task 3 `test_env_example_readable`, Task 4 `test_cat_env_example_allowed`.

---

### Task 1: 연구 문서 복사 + 단계·한도 설정 파일

**Files:**
- Move: 프로젝트 루트의 `T-CHIN_v2_개발및실험명세.md`, `T-CHIN_v2_논문초안.pdf` → `docs/research/tchin_v2/` (사용자가 루트에 넣어 둠, 미추적 파일이므로 `mv` 후 `git add`)
- Create: `config/stage.yaml`, `config/promotion_criteria.yaml`, `config/risk_limits.yaml`
- Modify: `.gitignore` (끝에 추가), `pyproject.toml` (dev deps에 `"pyyaml>=6.0"`)
- Test: `tests/unit/test_project_config.py`

**Interfaces:**
- Produces: `config/stage.yaml`의 최상위 키 `stage` (값 `S0`~`S4` 문자열). Task 5의 hook이 정규식 `^stage:\s*(S[0-4])\s*$`(multiline)로 읽는다.
- Produces: 킬스위치 로컬 파일 경로 `config/KILL_SWITCH` (존재 = 정지). gitignore 대상.

- [ ] **Step 1: 실패하는 테스트 작성** — `tests/unit/test_project_config.py`

```python
import yaml
from pathlib import Path

CONFIG = Path("config")

def load(name):
    return yaml.safe_load((CONFIG / name).read_text(encoding="utf-8"))

def test_stage_starts_at_research():
    data = load("stage.yaml")
    assert data["stage"] == "S0"
    assert data["updated_by"] == "user"

def test_promotion_criteria_values_are_unset():
    data = load("promotion_criteria.yaml")
    for stage in ("S0_to_S1", "S1_to_S2", "S2_to_S3", "S3_to_S4"):
        assert stage in data
        assert all(v is None for v in data[stage].values()), stage

def test_risk_limits_values_are_unset():
    data = load("risk_limits.yaml")
    for key in ("max_daily_loss_pct", "max_position_weight_pct", "max_order_value_krw",
                "max_orders_per_day", "allowed_symbols", "s3_capital_krw"):
        assert key in data and data[key] is None, key

def test_research_docs_copied():
    assert Path("docs/research/tchin_v2/T-CHIN_v2_개발및실험명세.md").stat().st_size > 10_000

def test_gitignore_covers_local_state():
    text = Path(".gitignore").read_text(encoding="utf-8")
    for pattern in ("config/KILL_SWITCH", "*.pt", "*.ckpt", "experiments/**/artifacts/"):
        assert pattern in text
```

- [ ] **Step 2: 실패 확인** — `PYTHONPATH=. .venv/Scripts/python.exe -m pytest tests/unit/test_project_config.py -q -p no:cacheprovider` → FAIL (FileNotFoundError)

- [ ] **Step 3: 파일 작성**
  - 연구 문서 2개를 루트에서 `docs/research/tchin_v2/`로 이동.
  - `config/stage.yaml`: 키 `stage: S0`, `updated_at: 2026-12-19`, `updated_by: user`. 맨 위 주석: "사용자만 수정 (Claude 수정은 hook으로 차단)", 단계 목록 `S0 연구 | S1 백테스트 | S2 모의투자 | S3 실계좌 소액 | S4 실계좌 운영`.
  - `config/promotion_criteria.yaml`: 키 `S0_to_S1`(`primary_metric`, `min_oos_improvement`, `ci_level`, `baseline_models`), `S1_to_S2`(`min_sharpe`, `max_drawdown_pct`, `min_trades`, `backtest_period`), `S2_to_S3`(`paper_trading_weeks`, `max_paper_drawdown_pct`, `max_ops_incidents`), `S3_to_S4`(`live_small_weeks`, `max_live_drawdown_pct`). 값은 모두 `null`, 각 키에 한 줄 한국어 주석. 맨 위 주석: "해당 단계 시험 시작 전에 사용자가 입력. 시험 후 변경 시 그 시험은 무효".
  - `config/risk_limits.yaml`: 키 `max_daily_loss_pct`, `max_position_weight_pct`, `max_order_value_krw`, `max_orders_per_day`, `allowed_symbols`, `s3_capital_krw` 모두 `null` + 주석. 맨 위 주석: "S2 시작 전 사용자가 입력. 값이 null이면 매매 모듈은 주문을 거부해야 한다".
  - `.gitignore` 끝에 `# Trading / experiments local state` 블록: `config/KILL_SWITCH`, `*.pt`, `*.ckpt`, `experiments/**/artifacts/`, `data/local/last_pipeline_run.json`.
  - `pyproject.toml` dev deps에 `"pyyaml>=6.0",` 추가 후 `uv lock`.

- [ ] **Step 4: 통과 확인** — 같은 명령 → 5 passed

- [ ] **Step 5: 커밋** — `git add docs/research config .gitignore pyproject.toml uv.lock tests/unit/test_project_config.py && git commit -m "Add stage/limit config skeletons and T-CHIN research docs"`

---

### Task 2: hook 공통 모듈 + `guard_protected_files.py`

**Files:**
- Create: `.claude/hooks/_common.py`, `.claude/hooks/guard_protected_files.py`
- Create: `tests/hooks/__init__.py`, `tests/hooks/conftest.py`
- Test: `tests/hooks/test_guard_protected_files.py`

**Interfaces:**
- Produces (`_common.py`, 이후 모든 hook이 import — 각 스크립트는 `sys.path.insert(0, os.path.dirname(__file__))` 후 `import _common`):
  - `read_event() -> dict` — stdin JSON, 실패 시 `{}`.
  - `project_root(event: dict) -> str` — `CLAUDE_PROJECT_DIR` 또는 `event["cwd"]`.
  - `rel_path(path: str, root: str) -> Optional[str]` — 루트 기준 정규화 상대경로(`/`, 소문자). 상대경로 입력은 루트에 붙여 해석. 루트 밖이면 `None`.
  - `protection_level(rel: str) -> Optional[str]` — `"deny"` / `"ask"` / `None` (Global Constraints의 보호 경로).
  - `emit_pre(decision: str, reason: str) -> None`, `emit_post_block(reason: str) -> None`, `emit_session_context(text: str) -> None` — Global Constraints 형식대로 stdout 출력.
- Produces (`tests/hooks/conftest.py`): fixture `run_hook(name: str, event: dict, root: Path) -> Optional[dict]` — `[sys.executable, ".claude/hooks/<name>.py"]`를 subprocess로 실행(입력 JSON stdin, env `CLAUDE_PROJECT_DIR=str(root)`, `PYTHONUTF8=1`), 종료코드 0을 assert, stdout이 비면 `None`, 아니면 파싱한 dict. fixture `fake_root(tmp_path) -> Path`.
- Produces: 헬퍼 `decision(out) -> Optional[str]` (conftest에 함수로) — `out["hookSpecificOutput"]["permissionDecision"]` 또는 `None`.

- [ ] **Step 1: 실패하는 테스트 작성** — `tests/hooks/test_guard_protected_files.py`

```python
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
```

- [ ] **Step 2: 실패 확인** — `... -m pytest tests/hooks/test_guard_protected_files.py -q -p no:cacheprovider` → FAIL (스크립트 없음)

- [ ] **Step 3: 구현** — `_common.py`의 Interfaces 함수들, `guard_protected_files.py`: `tool_input`의 `file_path` 또는 `notebook_path`를 `rel_path` → `protection_level` → deny면 사유 "`<rel>`은(는) 사용자가 직접 수정해야 하는 보호 파일입니다 (단계·한도·hook 설정).", ask면 "`<rel>`은(는) 위험관리/실전 주문 코드입니다. 이 수정을 승인하시겠습니까?". 경로 정규화는 `os.path.normcase(os.path.abspath(...))` 대신 문자열 단계로: `\`→`/`, 소문자화, 루트도 동일 정규화 후 접두사 비교(테스트의 Windows 경로가 Linux에서도 판정되도록).

- [ ] **Step 4: 통과 확인** — 같은 명령 → 전부 PASS

- [ ] **Step 5: 커밋** — `git add .claude/hooks tests/hooks && git commit -m "Add protected-file guard hook"`

---

### Task 3: `guard_secrets.py`

**Files:**
- Modify: `.claude/hooks/_common.py` (비밀 패턴 추가)
- Create: `.claude/hooks/guard_secrets.py`
- Test: `tests/hooks/test_guard_secrets.py`

**Interfaces:**
- Consumes: Task 2의 `_common` 함수들, `run_hook`, `decision`.
- Produces (`_common.py`):
  - `is_env_file(path: str) -> bool` — basename이 `.env` 또는 `.env.<무엇>` 또는 `*.env`이면 True, 단 `.env.example`은 False.
  - `find_secrets(text: str) -> List[str]` — 발견된 패턴 이름 목록. 패턴:
    - `postgres_url_with_password`: `postgres(?:ql)?(?:\+\w+)?://[^:\s/@]+:([^@\s]+)@([^\s/:'"]+)` — 단 비밀번호가 `YOUR_PASSWORD`/`pass`/`password`/`***`/`<...>`로 시작하는 자리표시자이거나 호스트가 `example.com`·`localhost`·`127.0.0.1`·`YOUR_HOST`이면 제외
    - `anthropic_key`: `sk-ant-[A-Za-z0-9_-]{20,}`
    - `aws_key`: `AKIA[0-9A-Z]{16}`
    - `private_key`: `-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----`
    - `jwt`: `eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.`
    - `kis_app_credential`: `(?i)app_?(?:key|secret)["']?\s*[=:]\s*["']?[A-Za-z0-9+/=]{30,}`

- [ ] **Step 1: 실패하는 테스트 작성** — `tests/hooks/test_guard_secrets.py`

```python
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
```

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: 구현** — Read/Grep: `file_path`/`path`가 `is_env_file`이면 deny("`.env` 계열 파일은 비밀정보라 읽을 수 없습니다. 변수 이름은 `.env.example`을 보세요."). Edit/Write/NotebookEdit/MultiEdit: `content`, `new_string`, `new_source`, `edits[*].new_string`을 이어 `find_secrets` → 있으면 deny("비밀정보로 보이는 값(<패턴 이름들>)이 포함되어 있습니다. `.env`/GitHub Secrets에 두고 `os.environ`으로 읽으세요.").
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: 커밋** — `git commit -m "Add secret guard hook"`

---

### Task 4: `guard_bash.py`

**Files:**
- Create: `.claude/hooks/guard_bash.py`
- Test: `tests/hooks/test_guard_bash.py`

**Interfaces:**
- Consumes: `_common.find_secrets`, `is_env_file`, `protection_level`, `emit_pre`, `run_hook`, `decision`.
- Produces: 없음.

판정 규칙 (위에서부터, 첫 deny에서 멈춤):
1. 명령에 `openapi.koreainvestment.com`(뒤에 `vts` 없는 실전 도메인) 또는 정규식 `TRADING_MODE\s*=\s*["']?live` → deny("실전 매매 경로는 Claude가 실행할 수 없습니다").
2. `git push`에 `--force` 또는 ` -f`(단 `--force-with-lease`는 허용), 또는 명령 어디든 `--no-verify` → deny.
3. 명령의 토큰 중 `is_env_file`인 것이 있으면 deny (`.env.example`은 허용).
4. DENY 보호 경로 문자열이 명령에 있고, 쓰기 동사(`>`, `sed -i`, `rm `, `mv `, `cp `, `tee `, `Set-Content`, `Out-File`, `Remove-Item`, `git checkout`, `git restore`) 중 하나가 있으면 deny. 읽기(`cat`, `git diff`)는 허용.
5. 명령에 `git commit`이 있으면 루트에서 `git diff --cached -U0`의 추가 줄을 `find_secrets`로 검사. 명령에 `git add`도 있으면 `git diff -U0`(미스테이징)와 `git ls-files --others --exclude-standard`의 각 파일(1MB 이하, utf-8 디코딩 가능한 것) 내용도 검사. 발견 시 deny(파일명·패턴 이름만 표시).

- [ ] **Step 1: 실패하는 테스트 작성** — `tests/hooks/test_guard_bash.py`. fixture `git_root`: `fake_root`에서 `git init -q`, `git config user.email t@t`, `git config user.name t`.

```python
import subprocess, pytest
from tests.hooks.conftest import decision

SECRET = "postgresql://postgres.abc:s3cretPw0308@db.supabase.com:6543/postgres"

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
```

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: 구현** — 위 판정 규칙. 토큰 분리는 `shlex.split(cmd, posix=True)` 실패 시 공백 분리로 폴백, 각 토큰에서 따옴표·`;|&()` 제거 후 판정. git 호출은 `subprocess.run(..., cwd=root, capture_output=True, timeout=20)`이고, 실패하면 해당 검사는 건너뛴다(허용).
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: 커밋** — `git commit -m "Add bash command guard hook"`

---

### Task 5: `run_leakage_tests.py` + `session_context.py`

**Files:**
- Create: `.claude/hooks/run_leakage_tests.py`, `.claude/hooks/session_context.py`
- Test: `tests/hooks/test_run_leakage_tests.py`, `tests/hooks/test_session_context.py`

**Interfaces:**
- Consumes: `_common.rel_path`, `emit_post_block`, `emit_session_context`, Task 1의 `config/stage.yaml`·`config/KILL_SWITCH`.
- `run_leakage_tests.py` 상수: `TRIGGER_PREFIXES = ("tchin/data/", "tchin/train/walk_forward", "services/data_gateway/", "pipelines/")`, `LEAKAGE_TESTS = ("tests/tchin/test_leakage.py", "tests/integration/test_market_data_quality.py")`, 타임아웃 180초.
  - 동작: PostToolUse의 Edit/Write/NotebookEdit, 수정 경로가 TRIGGER에 해당할 때만. 존재하는 LEAKAGE_TESTS만 모아 실행하고, 하나도 없으면 조용히 종료. 인터프리터는 루트의 `.venv/Scripts/python.exe` 또는 `.venv/bin/python` 중 존재하는 것, 없으면 `sys.executable`. 명령: `<py> -m pytest <tests> -q -x -p no:cacheprovider`, env에 `PYTHONPATH=<root>`. 실패(종료코드 ≠0)면 `emit_post_block("누수/데이터 계약 테스트 실패:\n" + 출력 마지막 30줄)`. 타임아웃이면 block("누수 테스트가 180초 안에 끝나지 않았습니다").
- `session_context.py` 출력 텍스트 형식(정확히 3줄):
  ```
  [프로젝트 단계] S0 (연구) — 단계 상향은 사용자만. 확인: config/stage.yaml
  [킬스위치] 해제   ← config/KILL_SWITCH 존재 시 "작동 중 (매매 정지)"
  [최근 파이프라인] 기록 없음   ← data/local/last_pipeline_run.json 존재 시 그 JSON의 "finished_at"·"status"
  ```
  단계 이름 매핑: S0 연구, S1 백테스트, S2 모의투자, S3 실계좌 소액, S4 실계좌 운영. stage.yaml이 없거나 파싱 불가면 `[프로젝트 단계] 알 수 없음 — config/stage.yaml 확인 필요`.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/hooks/test_run_leakage_tests.py
def post(path):
    return {"hook_event_name": "PostToolUse", "tool_name": "Edit", "tool_input": {"file_path": path}}

def write_test(root, body):
    p = root / "tests/tchin/test_leakage.py"; p.parent.mkdir(parents=True); p.write_text(body, encoding="utf-8")

def test_untriggered_path_does_nothing(run_hook, fake_root):
    write_test(fake_root, "def test_x():\n    assert False\n")
    assert run_hook("run_leakage_tests", post(str(fake_root / "app/page.jsx")), fake_root) is None

def test_no_tests_present_does_nothing(run_hook, fake_root):
    assert run_hook("run_leakage_tests", post(str(fake_root / "tchin/data/features.py")), fake_root) is None

def test_failing_leakage_test_blocks(run_hook, fake_root):
    write_test(fake_root, "def test_x():\n    assert 1 == 2, 'future leak'\n")
    out = run_hook("run_leakage_tests", post(str(fake_root / "tchin/data/features.py")), fake_root)
    assert out["decision"] == "block" and "누수" in out["reason"]

def test_passing_leakage_test_silent(run_hook, fake_root):
    write_test(fake_root, "def test_x():\n    assert True\n")
    assert run_hook("run_leakage_tests", post(str(fake_root / "services/data_gateway/x.py")), fake_root) is None
```

```python
# tests/hooks/test_session_context.py
import json

def ctx(run_hook, root):
    return run_hook("session_context", {"hook_event_name": "SessionStart"}, root)["hookSpecificOutput"]["additionalContext"]

def test_stage_and_defaults(run_hook, fake_root):
    (fake_root / "config").mkdir(); (fake_root / "config/stage.yaml").write_text("stage: S2\n", encoding="utf-8")
    text = ctx(run_hook, fake_root)
    assert "S2 (모의투자)" in text and "[킬스위치] 해제" in text and "기록 없음" in text

def test_kill_switch_and_last_run(run_hook, fake_root):
    (fake_root / "config").mkdir(); (fake_root / "config/stage.yaml").write_text("stage: S0\n", encoding="utf-8")
    (fake_root / "config/KILL_SWITCH").write_text("", encoding="utf-8")
    (fake_root / "data/local").mkdir(parents=True)
    (fake_root / "data/local/last_pipeline_run.json").write_text(json.dumps({"finished_at": "2026-12-19T18:40", "status": "success"}), encoding="utf-8")
    text = ctx(run_hook, fake_root)
    assert "작동 중" in text and "2026-12-19T18:40" in text and "success" in text

def test_missing_stage_file(run_hook, fake_root):
    assert "알 수 없음" in ctx(run_hook, fake_root)
```

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: 구현** (Interfaces 그대로). 이 테스트의 fake_root에는 `.venv`가 없으므로 `sys.executable`(=pytest가 있는 venv)이 쓰인다.
- [ ] **Step 4: 통과 확인** → `... -m pytest tests/hooks -q -p no:cacheprovider` 전부 PASS
- [ ] **Step 5: 커밋** — `git commit -m "Add leakage-test and session-context hooks"`

---

### Task 6: 루트 `CLAUDE.md` 개정 + 리포트 규칙 이동 + README

**Files:**
- Modify: `CLAUDE.md` (전면 개정)
- Create: `services/report_service/CLAUDE.md` (기존 CLAUDE.md의 "Agent Behavior Principles"부터 끝까지 + "Architecture"·"Key Files" 표를 이동)
- Modify: `README.md` (5행 "자동매매·주문 API·매수매도 추천 기능은 없습니다." 교체, 단계 관문 소개 추가)
- Test: `tests/unit/test_claude_guidance.py` (이 작업에서 생성, Task 7~9에서 확장)

**Interfaces:**
- Produces: `tests/unit/test_claude_guidance.py` 안의 헬퍼 `read(path: str) -> str`(utf-8).

루트 CLAUDE.md 구성 (spec §7.1, 순서대로 이 제목들):
`# CLAUDE.md` → `## 프로젝트` (한 줄 정의 + 최종 흐름 다이어그램) → `## 현재 단계` (`config/stage.yaml`, S0~S4 표, 단계에 맞지 않는 작업은 먼저 확인) → `## 절대 원칙` (spec §7.1-3의 6개 항목) → `## 매매 의견 원칙` (spec §7.1-4) → `## 환경 설정` (기존 한글 경로 주의 + uv 주의, 기존 문구 유지) → `## 명령어` (테스트·CLI·일일 파이프라인: 현재 존재하는 것만) → `## 지침 지도` (폴더별 CLAUDE.md 4개, skills 5개, agents 4개, hooks 5개를 한 줄씩).

- [ ] **Step 1: 실패하는 테스트 작성**

```python
from pathlib import Path

def read(path):
    return Path(path).read_text(encoding="utf-8")

def test_root_claude_md_is_short_and_has_sections():
    text = read("CLAUDE.md")
    assert len(text.splitlines()) <= 150
    for heading in ("## 프로젝트", "## 현재 단계", "## 절대 원칙", "## 매매 의견 원칙",
                    "## 환경 설정", "## 명령어", "## 지침 지도"):
        assert heading in text, heading
    assert "config/stage.yaml" in text and "--no-install-project" in text

def test_report_rules_moved():
    text = read("services/report_service/CLAUDE.md")
    assert "Required Report Sections" in text or "12개 섹션" in text
    assert "Required Report Sections" not in read("CLAUDE.md")

def test_readme_no_longer_denies_trading():
    assert "자동매매·주문 API·매수매도 추천 기능은 없습니다" not in read("README.md")
```

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: 작성** (위 구성)
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: 커밋** — `git commit -m "Rewrite root CLAUDE.md for staged forecasting/trading project"`

---

### Task 7: 폴더별 CLAUDE.md (`tchin/`, `trading/`, `app/`)

**Files:**
- Create: `tchin/CLAUDE.md`, `trading/CLAUDE.md`, `app/CLAUDE.md` (`tchin/`, `trading/`에는 패키지 코드를 만들지 않는다. CLAUDE.md만)
- Test: `tests/unit/test_claude_guidance.py` (추가)

내용은 spec §7.2·§7.3·§7.4 항목을 그대로 채운다. 각 파일 첫 줄은 `# <폴더> 지침`, spec 원문 경로 `docs/research/tchin_v2/T-CHIN_v2_개발및실험명세.md`를 tchin에서 참조.

- [ ] **Step 1: 테스트 추가**

```python
def test_tchin_guidance():
    text = read("tchin/CLAUDE.md")
    for must in ("docs/research/tchin_v2/T-CHIN_v2_개발및실험명세.md", "available_at", "{1,5,20,60,120}",
                 "P0", "P7", "manifest", "기대 종가", "test_leakage"):
        assert must in text, must

def test_trading_guidance():
    text = read("trading/CLAUDE.md")
    for must in ("PaperBroker", "LiveBroker", "TRADING_MODE=live", "config/KILL_SWITCH",
                 "config/risk_limits.yaml", "슬리피지", "openapivts.koreainvestment.com:29443"):
        assert must in text, must

def test_app_guidance():
    text = read("app/CLAUDE.md")
    for must in ("로그인", "킬스위치", "읽기 전용", "모델 버전"):
        assert must in text, must
```

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: 작성**
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: 커밋** — `git commit -m "Add folder-level guidance for tchin, trading, app"`

---

### Task 8: Skills 5개

**Files:**
- Create: `.claude/skills/{run-experiment,add-data-source,run-backtest,promote-model,daily-ops-check}/SKILL.md`
- Test: `tests/unit/test_claude_guidance.py` (추가)

각 SKILL.md: YAML frontmatter(`name`, `description` — "Use when ..."으로 시작하는 한 문장, 언제 쓰는지), 본문 `## 절차`(체크리스트 `- [ ]`), `## 완료 조건`. 절차 내용은 spec §7.5 표의 "핵심 절차"를 단계별로 풀어 쓴다. `promote-model`은 "파일을 수정하지 않고 사용자에게 승인 요청만 한다"를 명시.

- [ ] **Step 1: 테스트 추가**

```python
import re, yaml

SKILLS = {"run-experiment": "experiment-reviewer", "add-data-source": "leakage-auditor",
          "run-backtest": "backtest-validator", "promote-model": "promotion_criteria.yaml",
          "daily-ops-check": "fallback"}

def frontmatter(text):
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    assert m, "frontmatter missing"
    return yaml.safe_load(m.group(1))

def test_skills():
    for name, must in SKILLS.items():
        text = read(f".claude/skills/{name}/SKILL.md")
        fm = frontmatter(text)
        assert fm["name"] == name and fm["description"].startswith("Use when")
        assert "## 절차" in text and "## 완료 조건" in text and must in text, name
```

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: 작성**
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: 커밋** — `git commit -m "Add project skills for experiments, data, backtest, promotion, ops"`

---

### Task 9: Subagents 4개

**Files:**
- Create: `.claude/agents/{leakage-auditor,experiment-reviewer,backtest-validator,trading-safety-reviewer}.md`
- Test: `tests/unit/test_claude_guidance.py` (추가)

각 파일: frontmatter `name`, `description`(언제 호출하는지), `tools: Read, Grep, Glob, Bash`. 본문: 역할, 점검 목록(spec §7.7 "주로 보는 것"을 항목별로), "파일 수정·git 쓰기 명령 금지, Bash는 테스트·조회용", 보고 형식 `판정: 통과 | 조건부 | 실패` + 근거는 `파일:줄`.

- [ ] **Step 1: 테스트 추가**

```python
AGENTS = ("leakage-auditor", "experiment-reviewer", "backtest-validator", "trading-safety-reviewer")

def test_agents_are_read_only():
    for name in AGENTS:
        text = read(f".claude/agents/{name}.md")
        fm = frontmatter(text)
        assert fm["name"] == name and fm["description"]
        tools = {t.strip() for t in fm["tools"].split(",")}
        assert tools == {"Read", "Grep", "Glob", "Bash"}, name
        assert "통과" in text and "조건부" in text and "실패" in text and "파일:줄" in text
```

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: 작성**
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: 커밋** — `git commit -m "Add read-only review subagents"`

---

### Task 10: `.claude/settings.json` 등록 (마지막)

**Files:**
- Create: `.claude/settings.json`
- Test: `tests/hooks/test_settings_registration.py`

등록 내용 (`"hooks"` 키):
- `PreToolUse`: matcher `Edit|Write|MultiEdit|NotebookEdit` → `guard_protected_files`, `guard_secrets`; matcher `Read|Grep` → `guard_secrets`; matcher `Bash` → `guard_bash`.
- `PostToolUse`: matcher `Edit|Write|MultiEdit|NotebookEdit` → `run_leakage_tests` (`"timeout": 200`).
- `SessionStart`: → `session_context`.
- 각 항목 `{"type": "command", "command": "PYTHONUTF8=1 python \"$CLAUDE_PROJECT_DIR/.claude/hooks/<name>.py\""}`.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
import json, re
from pathlib import Path

def test_all_hooks_registered_and_exist():
    cfg = json.loads(Path(".claude/settings.json").read_text(encoding="utf-8"))
    commands = [h["command"] for ev in cfg["hooks"].values() for m in ev for h in m["hooks"]]
    names = {re.search(r"hooks/(\w+)\.py", c).group(1) for c in commands}
    assert names == {"guard_protected_files", "guard_secrets", "guard_bash", "run_leakage_tests", "session_context"}
    for n in names:
        assert Path(f".claude/hooks/{n}.py").exists()
    assert all("PYTHONUTF8=1" in c and "$CLAUDE_PROJECT_DIR" in c for c in commands)
    bash = [m for m in cfg["hooks"]["PreToolUse"] if m["matcher"] == "Bash"]
    assert bash and "guard_bash" in bash[0]["hooks"][0]["command"]
```

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: 작성**
- [ ] **Step 4: 통과 확인** — `... -m pytest tests/hooks tests/unit -q -p no:cacheprovider` 전부 PASS
- [ ] **Step 5: 수동 smoke (실제 등록 확인)** — 등록 후 이 세션에서 `config/stage.yaml`에 Edit를 시도 → 차단 메시지 확인, `cat .env` Bash 시도 → 차단 확인. hook이 Windows에서 실행되지 않으면(`python`을 못 찾는 등) 출력 오류를 사용자에게 보고하고 명령의 `python`을 `py -3`로 바꿀지 묻는다(이 파일은 이미 보호되므로 사용자 확인 필요).
- [ ] **Step 6: 커밋** — `git add .claude/settings.json tests/hooks/test_settings_registration.py && git commit -m "Register project hooks"`
