import re
from pathlib import Path

DOCS = Path("docs/research/tchin_v2")
SPEC = DOCS / "T-CHIN_v2_개발및실험명세.md"
PAPER_TXT = DOCS / "T-CHIN_v2_논문초안.txt"
REQ = DOCS / "REQUIREMENTS.md"
ID_RE = re.compile(r"^### (SPEC|PAPER)-§([0-9]+(?:\.[0-9]+)?|초록|재현성)-([0-9]{2})$", re.M)

def squash(text):  # 공백·줄바꿈 차이만 무시하는 비교 (PDF 추출 줄바꿈 대응)
    return re.sub(r"\s+", "", text)

def requirements():
    """[(source, section, quote)] — 각 ID 블록의 '> ' 줄을 이어 붙인 인용문."""
    text = REQ.read_text(encoding="utf-8")
    blocks = re.split(r"(?=^### (?:SPEC|PAPER)-§)", text, flags=re.M)
    out = []
    for b in blocks:
        m = ID_RE.match(b.splitlines()[0]) if b.strip() else None
        if not m:
            continue
        quote = " ".join(l[2:] for l in b.splitlines() if l.startswith("> "))
        out.append((m.group(1), m.group(2), quote))
    return out

def test_sources_present():
    assert SPEC.stat().st_size > 10_000
    assert (DOCS / "T-CHIN_v2_논문초안.pdf").stat().st_size > 100_000
    assert "===== PAGE 10 =====" in PAPER_TXT.read_text(encoding="utf-8")
    assert (DOCS / "T-CHIN_v2_논문_수식.md").exists()

def test_ids_unique_and_quoted():
    ids = ID_RE.findall(REQ.read_text(encoding="utf-8"))
    assert len(ids) == len(set(ids)) and len(ids) >= 120
    assert all(q for _, _, q in requirements())

def test_every_section_covered():
    reqs = requirements()
    spec_secs = {s.split(".")[0] for src, s, _ in reqs if src == "SPEC"}
    paper_secs = {s.split(".")[0] for src, s, _ in reqs if src == "PAPER"}
    assert {str(i) for i in range(0, 11)} <= spec_secs
    assert {str(i) for i in range(1, 9)} | {"초록", "재현성"} <= paper_secs

def test_quotes_are_verbatim():
    sources = {"SPEC": squash(SPEC.read_text(encoding="utf-8")),
               "PAPER": squash(PAPER_TXT.read_text(encoding="utf-8"))}
    bad = [q[:60] for src, _, q in requirements() if squash(q) not in sources[src]]
    assert not bad, f"원문에 없는 인용(의역 의심): {bad}"

def test_paper_specific_items_present():
    text = squash(REQ.read_text(encoding="utf-8"))
    for phrase in ("MCC", "PIT", "cacheparity", "운영추론에서실행하지않는다",
                   "혼용하지않는다", "동시에성립하는경로구간"):
        assert phrase in text, phrase

def test_deviations_header_and_rows_valid():
    text = (DOCS / "DEVIATIONS.md").read_text(encoding="utf-8")
    header = "| 요구사항 ID | 원문 | 변경 내용 | 이유 | 사용자 승인 일자 |"
    assert header in text
    rows = [l for l in text.splitlines() if l.startswith("|") and l != header and not l.startswith("|---")]
    req_text = REQ.read_text(encoding="utf-8")
    quotes = {}
    for b in re.split(r"(?=^### (?:SPEC|PAPER)-§)", req_text, flags=re.M):
        first = b.splitlines()[0] if b.strip() else ""
        if ID_RE.match(first):
            quotes[first[4:]] = "\n".join(l[2:] for l in b.splitlines() if l.startswith("> "))
    later = "\n".join((DOCS / f"REQUIREMENTS_{k}.md").read_text(encoding="utf-8") for k in ("RA", "HR", "STDF", "RB"))  # RA-TCHIN v2.1, HR-CHIN v1.0, STDF-Net v1.0, RB-HR-CHIN v1.0
    for b in re.split(r"(?=^### (?:RA|HR|STDF|RB)-)", later, flags=re.M):
        if b.startswith(("### RA-", "### HR-", "### STDF-", "### RB-")):
            quotes[b.splitlines()[0][4:]] = "\n".join(l[2:] for l in b.splitlines() if l.startswith("> "))
    # 표 칸 안의 원문 파이프는 \| 로 이스케이프해 적는다
    plain = lambda s: squash(s.replace("<br>", " ").replace("`", "").replace("\\|", "|"))  # noqa: E731
    for row in rows:
        cells = [c.strip() for c in re.split(r"(?<!\\) \| ", row.strip()[1:-1].strip())]
        assert len(cells) == 5, row[:80]
        rid, original, change, reason, approved = cells
        assert rid in quotes, rid
        assert plain(original) == plain(quotes[rid]), "원문 열은 REQUIREMENTS.md 인용과 글자 그대로여야 한다: " + rid
        assert change and reason
        assert approved == "(사용자 승인 대기)" or re.fullmatch(r"\d{4}-\d{2}-\d{2}", approved), approved
