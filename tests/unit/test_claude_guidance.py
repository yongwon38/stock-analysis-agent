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
