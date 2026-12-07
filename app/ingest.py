"""Build a replacement, owner-only index from a dedicated Markdown directory."""

import argparse
from dataclasses import dataclass
from datetime import date
from math import hypot, isfinite
import os
from pathlib import Path
import re
import sqlite3
import struct
import tempfile
import unicodedata

import yaml

TEAMS = {"all", "hr", "finance"}
DOC_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
HTML_COMMENT = re.compile(r"<!--.*?(?:-->|$)", re.S)
# Corpus-specific section quarantine; keep the other holiday sections available.
QUARANTINE = {("all-office-holiday-list", "notes-for-facilities-team")}

SCHEMA = """
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE documents (
    team TEXT NOT NULL, doc_id TEXT NOT NULL, title TEXT NOT NULL,
    date TEXT NOT NULL, version TEXT NOT NULL, PRIMARY KEY (team, doc_id)
) WITHOUT ROWID;
CREATE TABLE sections (
    team TEXT NOT NULL, doc_id TEXT NOT NULL, section_id TEXT NOT NULL,
    chapter TEXT, section TEXT NOT NULL, text TEXT NOT NULL, embedding BLOB NOT NULL,
    PRIMARY KEY (team, doc_id, section_id),
    FOREIGN KEY (team, doc_id) REFERENCES documents (team, doc_id)
) WITHOUT ROWID;
"""


class MetadataLoader(yaml.BaseLoader):
    """Keep lexical versions intact and reject ambiguous metadata."""

    def construct_mapping(self, node, deep=False):
        pairs = self.construct_pairs(node, deep=deep)
        if any(not isinstance(key, str) for key, _ in pairs):
            raise ValueError("Malformed metadata key")
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate metadata key")
        return result


@dataclass(frozen=True)
class Section:
    section_id: str
    chapter: str | None
    section: str
    text: str


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    team: str
    date: str
    version: str
    status: str
    body: str

    @property
    def order(self):
        parts = tuple(int(part) for part in self.version.split("."))
        while len(parts) > 1 and parts[-1] == 0:
            parts = parts[:-1]
        return parts, self.date


def parse_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8-sig")
    match = re.match(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|$)", raw, re.S)
    if not match:
        raise ValueError(f"{path.name}: expected YAML front matter")
    fields = ("doc_id", "title", "team", "date", "version", "status")
    try:
        metadata = yaml.load(match[1], Loader=MetadataLoader)
        if not isinstance(metadata, dict) or any(
            not isinstance(metadata.get(field), str) or not metadata[field].strip()
            for field in fields
        ):
            raise ValueError
        doc_id, title, team, iso_date, version, status = (metadata[k].strip() for k in fields)
        if (team not in TEAMS or not DOC_ID.fullmatch(doc_id)
                or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", iso_date)
                or not re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,6}){0,5}", version)
                or not re.fullmatch(r"current|superseded(?:\s.*)?", status, re.I)):
            raise ValueError
        date.fromisoformat(iso_date)
    except (ValueError, yaml.YAMLError):
        raise ValueError(f"{path.name}: invalid document metadata") from None
    return Document(doc_id, title, team, iso_date, version, status.lower(), raw[match.end():])


def current_documents(directory: Path) -> list[Document]:
    groups: dict[str, list[Document]] = {}
    for path in sorted(directory.glob("*.md")):
        if path.name.casefold() == "test_questions_all.md":
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{path.name}: expected a regular source file")
        doc = parse_document(path)
        groups.setdefault(doc.doc_id, []).append(doc)
    if not groups:
        raise ValueError("No Markdown documents found")
    chosen = []
    for revisions in groups.values():
        if len({item.team for item in revisions}) != 1:
            raise ValueError("Document revisions must have one consistent team")
        active = sorted(
            (item for item in revisions if item.status == "current"),
            key=lambda item: item.order, reverse=True,
        )
        if active:
            if len(active) > 1 and active[0].order == active[1].order:
                raise ValueError("Multiple indistinguishable current revisions")
            chosen.append(active[0])
    if not chosen:
        raise ValueError("No current documents found")
    return chosen


def slug(title: str) -> str:
    flat = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", flat.lower()).strip("-") or "section"


def split_sections(doc: Document, mode: str = "subsection") -> list[Section]:
    if mode not in {"chapter", "subsection"}:
        raise ValueError("Unknown chunk mode")
    sections = []
    seen: set[str] = set()
    chapter, heading = None, None
    heading_depth = 0
    skipped_depth = 0
    fence = None
    body: list[str] = []

    def flush():
        text = "\n".join(body).strip()
        if heading and text:
            base = slug(heading)
            section_id, suffix = base, 1
            while section_id in seen:
                suffix += 1
                section_id = f"{base}-{suffix}"
            seen.add(section_id)
            sections.append(Section(section_id, chapter if heading_depth == 3 else None, heading, text))
        body.clear()

    for line in HTML_COMMENT.sub("", doc.body).splitlines():
        marker = FENCE.match(line)
        if fence:
            if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
                fence = None
            if heading and not skipped_depth:
                body.append(line)
            continue
        if marker:
            fence = marker[1]
            if heading and not skipped_depth:
                body.append(line)
            continue
        match = HEADING.match(line)
        depth = len(match[1]) if match else 0
        if skipped_depth:
            if not depth or depth > skipped_depth:
                continue
            skipped_depth = 0
        if match:
            section = re.sub(r"\s+#+$", "", match[2]).strip()
            if (doc.doc_id, slug(section)) in QUARANTINE:
                if depth <= heading_depth:
                    flush()
                    heading, heading_depth = None, 0
                skipped_depth = depth
                continue
            if depth <= 2 or (depth == 3 and mode == "subsection" and chapter):
                flush()
                if depth <= 2:
                    chapter = section if depth == 2 else None
                heading, heading_depth = section, depth
                continue
        if heading:
            body.append(line)
    flush()
    return sections


def build_index(directory: Path, db_path: Path, embedder, mode: str = "subsection") -> dict:
    documents = current_documents(directory)
    entries = [(doc, item) for doc in documents for item in split_sections(doc, mode)]
    if not entries or len({doc.doc_id for doc, _ in entries}) != len(documents):
        raise ValueError("Each document must have at least one indexable section")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".index-", dir=db_path.parent)
    os.close(fd)
    db = None
    try:
        db = sqlite3.connect(temporary)
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO documents VALUES (?, ?, ?, ?, ?)", [
            (doc.team, doc.doc_id, doc.title, doc.date, doc.version) for doc in documents
        ])
        db.executemany("INSERT INTO settings VALUES (?, ?)", [
            ("embed_model", embedder.model), ("mode", mode),
        ])
        dim = None
        for offset in range(0, len(entries), 32):
            batch = entries[offset:offset+32]
            vectors = embedder.embed(["\n".join(filter(None, (doc.title, item.chapter, item.section, item.text)))
                                      for doc, item in batch])
            if len(vectors) != len(batch):
                raise ValueError("Embedding response length mismatch")
            rows = []
            for (doc, item), vector in zip(batch, vectors, strict=True):
                dim = len(vector) if dim is None else dim
                norm = hypot(*vector)
                if dim != len(vector) or not isfinite(norm) or norm <= 0:
                    raise ValueError("Invalid embedding")
                rows.append((doc.team, doc.doc_id, item.section_id, item.chapter,
                             item.section, item.text,
                             struct.pack(f"<{dim}f", *(value / norm for value in vector))))
            db.executemany("INSERT INTO sections VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        db.execute("INSERT INTO settings VALUES ('dimension', ?)", (str(dim),))
        db.commit()
        db.close()
        db = None
        os.replace(temporary, db_path)
    finally:
        if db is not None:
            db.close()
        Path(temporary).unlink(missing_ok=True)
    return {"documents": len(documents), "sections": len(entries), "mode": mode}


def main():
    from app.ollama import OllamaEmbedder
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=Path(os.getenv("SKA_DOCS", "demo_docs")))
    parser.add_argument("--db", type=Path, default=Path(os.getenv("SKA_DB", "var/index.sqlite3")))
    parser.add_argument("--mode", choices=["subsection", "chapter"], default="subsection")
    args = parser.parse_args()
    print(build_index(args.docs, args.db, OllamaEmbedder(), args.mode))


if __name__ == "__main__":
    main()
