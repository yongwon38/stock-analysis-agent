"""REQUIREMENTS_RA.md quotes both RA-TCHIN sources completely and word for word."""
import re
from pathlib import Path

DOCS = Path("docs/research/tchin_v2")
SOURCES = {"RA-SPEC": DOCS / "RA-TCHIN_v2.1_개발및실험명세.md", "RA-PAPER": DOCS / "RA-TCHIN_v2.1_논문초안.txt"}
ID = re.compile(r"^### (RA-SPEC|RA-PAPER)-§(\S+)-(\d+)$", re.M)
HEADER = ("RA-TCHIN v2.1  |  Research Draft", "2026-12-24", "Residual Axial Temporal CHIN  |  Teacher-Free")


def squash(t):
    return re.sub(r"\s+", "", t)


def blocks():
    text = (DOCS / "REQUIREMENTS_RA.md").read_text(encoding="utf-8")
    for b in re.split(r"(?=^### RA-)", text, flags=re.M)[1:]:
        m = ID.match(b)
        assert m, b[:60]
        quote = "\n".join(line[1:] for line in b.splitlines() if line.startswith(">"))
        yield m.group(1), m.group(0), quote, re.search(r"^상태: (\S.*?) \| 위치: (\S.*)$", b, re.M)


def test_ids_are_unique_and_every_item_has_a_status():
    items = list(blocks())
    assert len({i for _, i, _, _ in items}) == len(items) > 250
    assert all(q.strip() and s for _, _, q, s in items)


def test_quotes_cover_the_sources_verbatim():
    for name, path in SOURCES.items():
        source = path.read_text(encoding="utf-8")
        if name == "RA-PAPER":  # page headers and numbers of the extraction are not content
            source = "\n".join(l for l in source.splitlines() if l.strip() not in HEADER
                               and not re.fullmatch(r"\d|===== PAGE \d+ =====", l.strip()))
        rest = squash(source)
        for src, i, quote, _ in blocks():
            if src == name:
                q = squash(quote)
                assert q in rest, i
                rest = rest.replace(q, "\x00", 1)
        left = [x for x in rest.split("\x00") if x]
        titles = [x for x in left if not re.match(r"(#+|\d+(\.\d+)?\.?[가-힣A-Z])", x) and not re.fullmatch(r"[|\-:]+", x)]
        assert not titles, titles[:5]
