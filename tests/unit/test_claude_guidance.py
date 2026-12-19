import re
from pathlib import Path

import yaml


def read(path):
    return Path(path).read_text(encoding="utf-8")


def test_root_claude_md_is_short_and_has_sections():
    text = read("CLAUDE.md")
    assert len(text.splitlines()) <= 150
    for heading in ("## 프로젝트", "## 현재 단계", "## 절대 원칙", "## 매매 의견 원칙",
                    "## 환경 설정", "## 명령어", "## 지침 지도"):
        assert heading in text, heading
    assert "config/stage.yaml" in text and "--no-install-project" in text
    assert "임의로 생략·단순화·변경" in text and "DEVIATIONS.md" in text and "REQUIREMENTS.md" in text
    assert "spec-fidelity-reviewer" in text
    # 방법론 원칙(1~3)·horizon은 ID + 원문 인용으로만 쓴다.
    ids = check_citations("CLAUDE.md")
    assert {"SPEC-§1-02", "SPEC-§1.2-03", "SPEC-§8.1-04", "SPEC-§9-07", "SPEC-§9-10"} <= ids


def test_report_rules_moved():
    text = read("services/report_service/CLAUDE.md")
    assert "Required Report Sections" in text or "12개 섹션" in text
    assert "Required Report Sections" not in read("CLAUDE.md")


def test_readme_no_longer_denies_trading():
    assert "자동매매·주문 API·매수매도 추천 기능은 없습니다" not in read("README.md")


DOCS = "docs/research/tchin_v2"
CITE_RE = re.compile(r"(?:SPEC|PAPER)-§(?:[0-9]+(?:\.[0-9]+)?|초록|재현성)-[0-9]{2}")


def squash(text):
    return re.sub(r"\s+", "", text)


RANGE_RE = re.compile(r"(" + CITE_RE.pattern + r")\s*~\s*(?:((?:SPEC|PAPER)-§[^\s-]+)-)?([0-9]{2})(?!\d)")


def cited_ids(text):
    """본문에 나온 ID. `A-01 ~ A-05`·`A-01~05` 범위는 구성원 ID 전체로 펼친다."""
    ids = set(CITE_RE.findall(text))
    for start, prefix, end in RANGE_RE.findall(text):
        head, first = start.rsplit("-", 1)
        if prefix and prefix != head:
            raise AssertionError(f"범위의 두 끝 절이 다름: {start} ~ {prefix}-{end}")
        assert int(first) <= int(end), f"잘못된 범위 {start}~{end}"
        ids |= {f"{head}-{n:02d}" for n in range(int(first), int(end) + 1)}
    return ids


def requirement_quotes():
    """{ID: 그 항목의 '> ' 인용줄을 이어 붙인 문자열(공백 제거)}"""
    quotes, cur = {}, None
    for line in read(f"{DOCS}/REQUIREMENTS.md").splitlines():
        m = re.match(r"^### (" + CITE_RE.pattern + r")\s*$", line)
        if m:
            cur = m.group(1)
            quotes[cur] = ""
        elif cur and line.startswith("> "):
            quotes[cur] += squash(line[2:])
    return quotes


def check_citations(path):
    """(1) 인용한 ID(범위 구성원 포함)가 REQUIREMENTS.md 항목으로 있고, (2) '> ' 인용줄이 원문(명세·논문
    추출본·논문 수식 md) 그대로이며, (3) 그 인용줄이 바로 앞 ID 줄이 가리키는 항목의 인용 안에 있는지.
    앞 ID 줄에 ID가 여럿이면 그중 하나의 인용에 들어 있으면 된다."""
    text = read(path)
    quotes = requirement_quotes()
    ids = cited_ids(text)
    assert ids, path
    assert ids <= set(quotes), f"{path}: REQUIREMENTS.md에 없는 ID {sorted(ids - set(quotes))}"
    sources = "".join(squash(read(f"{DOCS}/{name}")) for name in (
        "T-CHIN_v2_개발및실험명세.md", "T-CHIN_v2_논문초안.txt", "T-CHIN_v2_논문_수식.md"))
    owners = None
    for line in text.splitlines():
        if line.startswith("> "):
            body = squash(line[2:])
            assert body in sources, f"{path}: 원문에 없는 인용 {line[:60]}"
            assert owners, f"{path}: 앞에 ID가 없는 인용 {line[:60]}"
            assert any(body in quotes[i] for i in owners), \
                f"{path}: 인용이 앞 ID {sorted(owners)}의 항목 인용과 다름 {line[:60]}"
        elif CITE_RE.search(line):
            owners = cited_ids(line)
    return ids


def test_check_citations_catches_wrong_owner(tmp_path):
    good = tmp_path / "good.md"
    good.write_text("- **SPEC-§1.2-02**\n> 예측 cutoff τ 이하에서만 as-of join.\n"
                    "- SPEC-§1.2-01 ~ SPEC-§1.2-03, PAPER-§2.1-08~11\n", encoding="utf-8")
    assert {"SPEC-§1.2-02", "SPEC-§1.2-03", "PAPER-§2.1-10"} <= check_citations(good)
    bad = tmp_path / "bad.md"
    bad.write_text("- **SPEC-§1.2-03**\n> 예측 cutoff τ 이하에서만 as-of join.\n", encoding="utf-8")
    try:
        check_citations(bad)
    except AssertionError as e:
        assert "항목 인용과 다름" in str(e)
    else:
        raise AssertionError("다른 ID 밑의 인용을 잡지 못함")
    missing = tmp_path / "missing.md"
    missing.write_text("- SPEC-§1.2-01 ~ SPEC-§1.2-99\n", encoding="utf-8")
    try:
        check_citations(missing)
    except AssertionError as e:
        assert "없는 ID" in str(e)
    else:
        raise AssertionError("범위의 없는 ID를 잡지 못함")


def test_tchin_guidance():
    text = read("src/tchin/CLAUDE.md")
    for must in (f"{DOCS}/T-CHIN_v2_개발및실험명세.md", f"{DOCS}/T-CHIN_v2_논문초안.pdf",
                 f"{DOCS}/T-CHIN_v2_논문초안.txt", f"{DOCS}/T-CHIN_v2_논문_수식.md",
                 f"{DOCS}/REQUIREMENTS.md", "DEVIATIONS.md", "# REQ:", "spec-fidelity-reviewer"):
        assert must in text, must
    assert len(check_citations("src/tchin/CLAUDE.md")) >= 9


def test_trading_guidance():
    text = read("trading/CLAUDE.md")
    for must in ("PaperBroker", "LiveBroker", "TRADING_MODE=live", "config/KILL_SWITCH",
                 "config/risk_limits.yaml", "openapivts.koreainvestment.com:29443"):
        assert must in text, must
    assert any(i.startswith("PAPER-§7.2") for i in check_citations("trading/CLAUDE.md"))


def test_app_guidance():
    text = read("app/CLAUDE.md")
    for must in ("로그인", "킬스위치", "읽기 전용", "모델 버전"):
        assert must in text, must
    ids = check_citations("app/CLAUDE.md")
    assert any(i.startswith("PAPER-§6.3") for i in ids) and any(i.startswith("PAPER-§4.3") for i in ids)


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
    for name in ("run-experiment", "promote-model"):
        text = read(f".claude/skills/{name}/SKILL.md")
        assert "spec-fidelity-reviewer" in text and "REQUIREMENTS.md" in text, name


def test_skills_citations():
    for name in SKILLS:
        check_citations(f".claude/skills/{name}/SKILL.md")


AGENTS = ("leakage-auditor", "experiment-reviewer", "backtest-validator", "trading-safety-reviewer",
          "spec-fidelity-reviewer")


def test_spec_fidelity_reviewer_scope():
    text = read(".claude/agents/spec-fidelity-reviewer.md")
    assert "REQUIREMENTS.md" in text and "DEVIATIONS.md" in text and "사용자 승인" in text
    assert "## 입력/범위" in text and "# REQ:" in text and "출처 차이:" in text
    for src in ("T-CHIN_v2_개발및실험명세.md", "T-CHIN_v2_논문초안.txt", "T-CHIN_v2_논문_수식.md"):
        assert src in text, src


def test_agents_are_read_only():
    for name in AGENTS:
        text = read(f".claude/agents/{name}.md")
        fm = frontmatter(text)
        assert fm["name"] == name and fm["description"]
        tools = {t.strip() for t in fm["tools"].split(",")}
        assert tools == {"Read", "Grep", "Glob", "Bash"}, name
        assert "통과" in text and "조건부" in text and "실패" in text and "파일:줄" in text
        assert "파일 수정·git 쓰기" in text and ".env" in text, name


def test_agents_citations():
    # spec-fidelity-reviewer는 특정 요구사항이 아니라 REQUIREMENTS.md 전체를 기준으로 삼으므로 ID 인용이 없다.
    for name in AGENTS[:4]:
        check_citations(f".claude/agents/{name}.md")


GUIDANCE_FILES = (["CLAUDE.md", "src/tchin/CLAUDE.md", "trading/CLAUDE.md", "app/CLAUDE.md",
                   "services/report_service/CLAUDE.md"]
                  + [f".claude/skills/{name}/SKILL.md" for name in SKILLS]
                  + [f".claude/agents/{name}.md" for name in AGENTS])
BLOCK_START_RE = re.compile(r"^\s*(?:[-*+]\s|\d+[.)]\s|#|```)")


def lazy_continuations(text):
    """'>' 인용줄 바로 다음의 일반 문장 줄(빈 줄·인용줄·목록·제목·코드 펜스가 아닌 줄)은 렌더링 때 인용에
    합쳐진다(markdown lazy continuation). 그런 줄의 번호 목록."""
    lines = text.splitlines()
    return [i + 1 for i in range(1, len(lines))
            if lines[i - 1].lstrip().startswith(">") and lines[i].strip()
            and not lines[i].lstrip().startswith(">") and not BLOCK_START_RE.match(lines[i])]


def test_no_lazy_continuation_after_quotes():
    assert lazy_continuations("> 원문\n설명\n") == [2]
    assert lazy_continuations("> 원문\n\n설명\n- 항목\n> 원문\n- 항목\n") == []
    bad = {path: lazy_continuations(read(path)) for path in GUIDANCE_FILES}
    assert not any(bad.values()), {p: n for p, n in bad.items() if n}
