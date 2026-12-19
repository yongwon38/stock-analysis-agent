import re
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
    assert "임의로 생략·단순화·변경" in text and "DEVIATIONS.md" in text and "REQUIREMENTS.md" in text
    assert "spec-fidelity-reviewer" in text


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


def cited_ids(text):
    return set(CITE_RE.findall(text))


def check_citations(path):
    """인용한 ID가 REQUIREMENTS.md에 있고, '> ' 인용줄이 원문 그대로인지."""
    text = read(path)
    req = read(f"{DOCS}/REQUIREMENTS.md")
    ids = cited_ids(text)
    assert ids, path
    assert ids <= {f"{a}" for a in CITE_RE.findall(req)}, ids - set(CITE_RE.findall(req))
    sources = squash(read(f"{DOCS}/T-CHIN_v2_개발및실험명세.md")) + squash(read(f"{DOCS}/T-CHIN_v2_논문초안.txt"))
    for line in text.splitlines():
        if line.startswith("> "):
            assert squash(line[2:]) in sources, f"{path}: 원문에 없는 인용 {line[:60]}"
    return ids


def test_tchin_guidance():
    text = read("tchin/CLAUDE.md")
    for must in (f"{DOCS}/T-CHIN_v2_개발및실험명세.md", f"{DOCS}/T-CHIN_v2_논문초안.pdf",
                 f"{DOCS}/T-CHIN_v2_논문초안.txt", f"{DOCS}/T-CHIN_v2_논문_수식.md",
                 f"{DOCS}/REQUIREMENTS.md", "DEVIATIONS.md", "# REQ:", "spec-fidelity-reviewer"):
        assert must in text, must
    assert len(check_citations("tchin/CLAUDE.md")) >= 9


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
