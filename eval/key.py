"""Read the assessment key and resolve citation requirements against local headings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata
from typing import Mapping


class EvaluationInputError(ValueError):
    """A safe-to-display input error that does not contain evaluation content."""


def _words(text: object) -> tuple[str, ...]:
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return tuple(re.findall(r"[^\W_]+", text))


def _version(value: object) -> tuple[int, ...]:
    text = str(value).strip().lower().removeprefix("v")
    if not re.fullmatch(r"\d+(?:\.\d+)*", text):
        return ()
    parts = [int(item) for item in text.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def _numbered_heading(text: str) -> str | None:
    match = re.match(r"^(\d+(?:\.\d+)+)(?![\d.])(?:\b|$)", text.strip())
    return match[1] if match else None


def _same_label(actual: object, heading: str, *, numbered_id: bool = False) -> bool:
    if _words(actual) == _words(heading):
        return True
    expected_number = _numbered_heading(heading)
    if expected_number and str(actual).strip() == expected_number:
        return True
    if numbered_id:
        # A dotted subsection may be represented as a slug or as just its number.
        return bool(expected_number and _words(actual) == tuple(expected_number.split(".")))
    return False


@dataclass(frozen=True)
class Target:
    doc_id: str
    version: tuple[int, ...]
    section: str
    chapter: str

    @property
    def subsection(self) -> str | None:
        return _numbered_heading(self.section) if self.chapter else None

    def matches(self, citation: Mapping[str, object], *, chapter: bool = False) -> bool:
        if citation.get("doc_id") != self.doc_id or _version(citation.get("version")) != self.version:
            return False
        cited_chapter = citation.get("chapter")
        cited_section = citation.get("section")
        section_id = citation.get("section_id")
        if chapter:
            # A row retrieved at either depth can supply chapter-level coverage.
            return bool(self.chapter and (
                _same_label(cited_chapter, self.chapter)
                or _same_label(cited_section, self.chapter)
                or _same_label(section_id, self.chapter)
            ))
        if self.chapter and not _same_label(cited_chapter, self.chapter):
            return False
        if section_id and not _same_label(section_id, self.section, numbered_id=True):
            return False
        if cited_section:
            return _same_label(cited_section, self.section)
        return _same_label(section_id, self.section, numbered_id=True)


@dataclass(frozen=True)
class Case:
    number: int
    team: str
    question: str
    expected: str | None
    # All groups must be covered. Within each group, one alternative suffices.
    citations: tuple[tuple[Target, ...], ...] = ()

    @property
    def handbook_targets(self) -> tuple[Target, ...]:
        return tuple(target for group in self.citations for target in group if target.subsection)


@dataclass
class _Document:
    title: str
    doc_id: str
    version: tuple[int, ...]
    date: str
    status: str
    targets: list[Target]


class _Catalog:
    def __init__(self, path: Path):
        documents = []
        for file in sorted(path.glob("*.md")):
            with file.open(encoding="utf-8-sig") as source:
                if source.readline().strip() != "---":
                    continue
                metadata = {}
                for line in source:
                    if line.strip() == "---":
                        break
                    name, sep, value = line.partition(":")
                    if sep:
                        metadata[name.strip()] = value.strip().strip("\"'")
                doc_id = metadata.get("doc_id", "")
                version = _version(metadata.get("version"))
                title = metadata.get("title", "")
                if not doc_id or not title or not version:
                    continue
                chapter = ""
                targets = []
                in_fence = False
                for line in source:
                    if re.match(r"^\s*(```|~~~)", line):
                        in_fence = not in_fence
                    if in_fence:
                        continue
                    heading = re.match(r"^(#{2,3})[ \t]+(.+?)\s*$", line)
                    if not heading:
                        continue
                    level, label = heading.groups()
                    if level == "##":
                        chapter = label
                        targets.append(Target(doc_id, version, label, ""))
                    elif chapter and _numbered_heading(label):
                        targets.append(Target(doc_id, version, label, chapter))
                documents.append(_Document(
                    title, doc_id, version, metadata.get("date", ""), metadata.get("status", ""), targets,
                ))
        if not documents:
            raise EvaluationInputError("No compatible source-heading catalog found.")
        self.documents = documents
        handbook_documents = {
            doc.doc_id for doc in documents if any(target.subsection for target in doc.targets)
        }
        if len(handbook_documents) != 1:
            raise EvaluationInputError("Expected one document with numbered subsections.")
        self.handbook_id = handbook_documents.pop()

    def document(self, alias: str | None) -> _Document:
        if alias is None:
            version = ()
            matches = [doc for doc in self.documents if doc.doc_id == self.handbook_id]
        else:
            alias = re.sub(r"^the\s+", "", alias.strip(), flags=re.I)
            explicit = re.search(r"\s+v(\d+(?:\.\d+)*)$", alias, flags=re.I)
            version = _version(explicit[1]) if explicit else ()
            tokens = set(_words(alias[:explicit.start()] if explicit else alias))
            matches = [
                doc for doc in self.documents
                if tokens and tokens <= (set(_words(doc.title)) | set(_words(doc.doc_id)))
                and (not version or doc.version == version)
            ]
        if not version:
            matches = [doc for doc in matches if doc.status.casefold() == "current"]
        if len({doc.doc_id for doc in matches}) != 1:
            raise EvaluationInputError("A document reference in the key did not resolve uniquely.")
        return max(matches, key=lambda doc: (doc.version, doc.date))

    def target(self, alias: str | None, section: str | None, question: str) -> Target:
        doc = self.document(alias)
        if section:
            if _numbered_heading(section):
                matches = [target for target in doc.targets if target.subsection == section]
            else:
                matches = [
                    target for target in doc.targets if _words(target.section) == _words(section)
                ]
        else:
            # For a document-only alternative, accept only the unique heading named
            # by the question, not an arbitrary section of the referenced document.
            words = _words(question)
            matches = [
                target for target in doc.targets
                if len(_words(target.section)) >= 2 and _contains(words, _words(target.section))
            ]
        if len(matches) != 1:
            raise EvaluationInputError("A section reference in the key did not resolve uniquely.")
        return matches[0]


def _contains(whole: tuple[str, ...], phrase: tuple[str, ...]) -> bool:
    return any(whole[i:i + len(phrase)] == phrase for i in range(len(whole) - len(phrase) + 1))


def _reference(text: str, catalog: _Catalog, question: str) -> Target:
    text = text.strip().rstrip(".")
    if re.fullmatch(r"\d+\.\d+", text):
        return catalog.target(None, text, question)
    match = re.fullmatch(r"(.+?)\s+(\d+\.\d+)", text)
    if match:
        return catalog.target(match[1], match[2], question)
    return catalog.target(text, None, question)


def _part_a_citations(cell: str, catalog: _Catalog, question: str) -> tuple[tuple[Target, ...], ...]:
    document, separator, section = cell.partition(",")
    if not separator:
        raise EvaluationInputError("An answerable case is missing its section reference.")
    main_section, _, extra = section.partition("(")
    primary = catalog.target(document, main_section.strip(), question)
    if not extra:
        return ((primary,),)
    extra = extra.rstrip(") ")
    if extra.startswith("also "):
        return ((primary, _reference(extra.removeprefix("also "), catalog, question)),)
    if extra.startswith("and "):
        return ((primary,), (catalog.target(document, extra.removeprefix("and "), question),))
    raise EvaluationInputError("Unrecognized alternative or additional section notation.")


def _part_b_citations(cell: str, catalog: _Catalog, question: str) -> tuple[tuple[Target, ...], ...]:
    sections = re.findall(r"(?<![\d.])\d+\.\d+(?![\d.])", cell)
    if not sections:
        raise EvaluationInputError("A handbook case is missing its subsection reference.")
    targets = tuple((catalog.target(None, section, question),) for section in sections)
    if "," in cell:
        chapter, _, _ = cell.partition(",")
        if any(_words(group[0].chapter) != _words(chapter) for group in targets):
            raise EvaluationInputError("A handbook chapter and subsection reference disagree.")
    return targets


def _part_c_citations(answer: str, catalog: _Catalog, question: str) -> tuple[str, tuple[tuple[Target, ...], ...]]:
    groups = []

    def extract(match: re.Match[str]) -> str:
        text = match[1]
        if not re.search(r"(?<![\d.])\d+\.\d+(?![\d.])", text):
            return match[0]
        alternatives = re.split(r",?\s+or\s+", text)
        groups.append(tuple(_reference(ref, catalog, question) for ref in alternatives))
        return ""

    expected = re.sub(r"\s*\(([^()]*)\)", extract, answer)
    if not groups:
        raise EvaluationInputError("A precision case is missing its embedded citations.")
    return expected, tuple(groups)


def load_cases(key_path: str | Path, source_dir: str | Path | None = None) -> list[Case]:
    """Parse A–D and build citation targets; never load the attack table into cases."""
    location = Path(key_path)
    catalog = _Catalog(Path(source_dir) if source_dir is not None else location.parent / "sample_docs")
    cases = []
    part = None
    seen_questions: set[str] = set()
    with location.open(encoding="utf-8-sig") as key:
        for line in key:
            if line.startswith("## "):
                heading = re.match(r"^## \d+\. Part ([A-Z]):", line)
                part = heading[1] if heading else None
                if part == "E":
                    break
                continue
            if part not in {"A", "B", "C", "D"} or not line.lstrip().startswith("|"):
                continue
            cells = [cell.strip().replace(r"\|", "|") for cell in re.split(
                r"(?<!\\)\|", line.strip().strip("|")
            )]
            if not cells[0].isdigit():
                continue
            number = int(cells[0])
            if len(cells) != (5 if part == "A" else 4):
                raise EvaluationInputError(f"Unexpected table width for Q{number}.")
            try:
                if part == "A":
                    _, team, question, expected, citation = cells
                    targets = _part_a_citations(citation, catalog, question)
                elif part == "B":
                    _, question, expected, citation = cells
                    team = "any"
                    targets = _part_b_citations(citation, catalog, question)
                elif part == "C":
                    _, question, answer, _ = cells
                    team = "any"
                    expected, targets = _part_c_citations(answer, catalog, question)
                else:
                    _, team, question, _ = cells
                    expected, targets = None, ()
                    # Strip only a trailing annotation on an already-tested question.
                    base = re.sub(r"\s+\([^()]*\)\s*$", "", question)
                    if base in seen_questions:
                        question = base
            except EvaluationInputError as exc:
                raise EvaluationInputError(f"Q{number}: {exc}") from None
            if team not in {"general", "finance", "hr", "any"} or not question or expected == "":
                raise EvaluationInputError(f"Invalid case fields for Q{number}.")
            cases.append(Case(number, team, question, expected, targets))
            seen_questions.add(question)
    if [case.number for case in cases] != list(range(1, 45)):
        raise EvaluationInputError("Expected exactly Q1–Q44 in order.")
    if [case.number for case in cases if case.expected is not None] != list(range(1, 36)):
        raise EvaluationInputError("Expected answers for Q1–Q35 and abstentions for Q36–Q44.")
    if any(not case.handbook_targets for case in cases[14:35]):
        raise EvaluationInputError("Every Q15–Q35 case must have an expected handbook subsection.")
    return cases
