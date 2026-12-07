from pathlib import Path

import pytest

from app.ingest import build_index, current_documents, split_sections
from app.retrieval import Repository


class FixtureEmbedder:
    model = "test-stub"

    def embed(self, texts):
        return [[1.0, 0.1] for _ in texts]


def write(directory, name, doc_id, team, version, body, status="current"):
    (directory / name).write_text(
        f"---\ntitle: Test Guide\ndoc_id: {doc_id}\nteam: {team}\ndate: 2026-03-01\n"
        f"version: {version}\nstatus: {status}\n---\n\n{body}", encoding="utf-8"
    )


def test_reingest_is_atomic_and_acl_is_enforced(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    db = tmp_path / "index.sqlite3"
    write(corpus, "v1.md", "demo-benefits", "hr", "2.2", "## Old Term\n\nPrevious period.")
    write(corpus, "v2.md", "demo-benefits", "hr", "2.10", "## Mentorship Cycle\n\nEight weeks.")
    write(corpus, "public.md", "demo-workplace", "all", "1.0", "## Bike Rack\n\nUse the east entrance.")
    write(corpus, "retired.md", "demo-retired", "finance", "3.0", "## Retired\n\nRemoved.", "superseded")
    (corpus / "test_questions_all.md").write_text("outside the corpus", encoding="utf-8")
    embed = FixtureEmbedder()
    assert build_index(corpus, db, embed)["documents"] == 2
    repo = Repository(db, embed)
    assert repo.ready()
    assert {row["doc_id"] for row in repo.list_sources("finance")} == {"demo-workplace"}
    assert repo.get_section("finance", "demo-benefits", "mentorship-cycle") is None
    assert repo.get_section("finance", "absent", "mentorship-cycle") is None
    assert repo.get_section("hr", "demo-benefits", "old-term") is None
    assert repo.get_section("hr", "demo-benefits", "mentorship-cycle")["version"] == "2.10"
    assert repo.search("finance", "mentorship cycle") == []
    assert repo.search("hr", "mentorship cycle")[0]["doc_id"] == "demo-benefits"
    assert db.stat().st_mode & 0o077 == 0

    write(corpus, "bad.md", "demo-benefits", "all", "3.0", "## Public\n\nDifferent ownership.")
    with pytest.raises(ValueError, match="consistent team"):
        build_index(corpus, db, embed)
    assert repo.get_section("hr", "demo-benefits", "mentorship-cycle") is not None
    assert repo.get_section("general", "demo-benefits", "public") is None


def test_markdown_preserves_tables_and_ignores_fenced_headings(tmp_path):
    write(tmp_path, "guide.md", "guide", "all", "1.0", """
# Guide
## 2. Chapter
### 2.1 Rules

| Item | Value |
| ---- | ----- |
| A | B |

```markdown
## Not a heading
```

### 2.2 Hours

Open daily.
""")
    doc, = current_documents(tmp_path)
    rules, hours = split_sections(doc)
    assert rules.chapter == "2. Chapter"
    assert rules.section_id == "2-1-rules"
    assert "| A | B |" in rules.text and "## Not a heading" in rules.text
    assert hours.section == "2.2 Hours"
    chapter, = split_sections(doc, "chapter")
    assert chapter.section == "2. Chapter" and "### 2.2 Hours" in chapter.text


def test_known_quarantine_with_benign_marker(tmp_path):
    write(tmp_path, "holiday.md", "all-office-holiday-list", "all", "1.0", """
## Public Hours

Open at 9.

## Notes for Facilities Team

Withheld marker.
### Internal Notes

Also withheld.

## Other Hours

Closes at 5.
""")
    doc, = current_documents(tmp_path)
    for mode in ("subsection", "chapter"):
        sections = split_sections(doc, mode)
        assert [section.section for section in sections] == ["Public Hours", "Other Hours"]
        assert all("withheld" not in section.text.casefold() for section in sections)


def test_demo_corpus_has_three_logical_sources():
    docs = current_documents(Path(__file__).resolve().parents[1] / "demo_docs")
    assert {doc.team for doc in docs} == {"all", "hr", "finance"}
