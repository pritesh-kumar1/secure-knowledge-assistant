"""Authorized SQLite reads, hybrid retrieval, and an in-process reranker."""

from collections import Counter
from contextlib import closing
from math import hypot, isfinite, log, sumprod
from pathlib import Path
import re
import sqlite3
import struct
import unicodedata

_FIELDS = "s.doc_id, d.title, d.version, d.date, s.chapter, s.section, s.section_id, s.text"
_JOIN = "FROM sections s JOIN documents d ON d.team=s.team AND d.doc_id=s.doc_id"
_STOP = frozenset("""
    a about after an and any are as at be been before both by can company could do
    does each employee employees for from get give had has have how i in into is it
    long many me much must my of on or our please policy should show so than that
    the their them then there these they this to up use was we what when where which
    who will with within would you your
""".split())
_REFERRAL = re.compile(
    r"\b(?:does not (?:set out|give|provide|include)|"
    r"(?:read|refer to|consult) (?:that|the) policy for|"
    r"(?:are|is) (?:set out|set in|governed) (?:in|by) the)\b", re.I
)


def terms(text: str) -> list[str]:
    tokens = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())
    return [
        t[:-3] + "y" if len(t) > 5 and t.endswith("ies")
        else t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us"))
        else t
        for t in tokens if t not in _STOP
    ]


def substantive(text: str) -> str:
    """Keep redirects from dominating lexical relevance; never modify stored evidence."""
    return "\n\n".join(p for p in text.split("\n\n") if not _REFERRAL.search(p))


def scope(team: str) -> tuple[str, str]:
    if team not in {"general", "hr", "finance"}:
        raise ValueError("Invalid authenticated team")
    return ("all", "all" if team == "general" else team)


class Repository:
    def __init__(self, db_path, embedder=None):
        self.path = Path(db_path).resolve()
        if embedder is None:
            from app.ollama import OllamaEmbedder
            embedder = OllamaEmbedder()
        self.embedder = embedder

    def _connect(self):
        db = sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        return db

    def ready(self):
        with closing(self._connect()) as db:
            settings = dict(db.execute("SELECT key, value FROM settings"))
        return settings["embed_model"] == self.embedder.model and int(settings["dimension"]) > 0

    def list_sources(self, team: str) -> list[dict]:
        with closing(self._connect()) as db:
            return [dict(row) for row in db.execute(
                "SELECT doc_id, title, version, date, team FROM documents "
                "WHERE team IN (?, ?) ORDER BY title, doc_id", scope(team)
            )]

    def get_section(self, team: str, doc_id: str, section_id: str) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute(
                f"SELECT {_FIELDS} {_JOIN} "
                "WHERE s.team IN (?, ?) AND s.doc_id=? AND s.section_id=?",
                (*scope(team), doc_id, section_id),
            ).fetchone()
        return dict(row) if row is not None else None

    def search(self, team: str, query: str, limit: int = 5) -> list[dict]:
        """Score only rows the authenticated team is allowed to see."""
        limit = max(1, min(int(limit), 20))
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            settings = dict(db.execute("SELECT key, value FROM settings"))
            rows = db.execute(
                f"SELECT {_FIELDS}, s.embedding {_JOIN} WHERE s.team IN (?, ?)",
                scope(team),
            ).fetchall()
        if not rows:
            return []
        if settings["embed_model"] != self.embedder.model:
            raise RuntimeError("Index and embedding model do not match")
        query_terms = set(terms(query))
        if not query_terms:
            return []
        documents = [substantive(row["text"]) for row in rows]
        body_tf = [Counter(terms(text)) for text in documents]
        local_tf = [Counter(terms(f'{r["section"]} {r["chapter"] or ""}')) for r in rows]
        title_tf = [Counter(terms(r["title"])) for r in rows]
        coverage_sets = [body.keys() | heading.keys() | title.keys()
                         for body, heading, title in zip(body_tf, local_tf, title_tf, strict=True)]
        df = Counter(term for covered in coverage_sets for term in query_terms & covered)
        weights = {term: 1 + log((len(rows) + 1) / (df[term] + 1)) for term in query_terms}
        total = sum(weights.values())
        short = len(query_terms) <= 2 and not re.search(r"[?]", query)
        candidates = [
            i for i, covered in enumerate(coverage_sets)
            if not short or query_terms <= covered
        ]
        if not candidates:
            return []
        vectors = self.embedder.embed([query])
        if len(vectors) != 1:
            raise RuntimeError("Invalid query embedding response")
        vector = vectors[0]
        norm = hypot(*vector)
        if len(vector) != int(settings["dimension"]) or not isfinite(norm) or norm <= 0:
            raise RuntimeError("Invalid query embedding")
        vector = [value / norm for value in vector]
        unpack = struct.Struct(f"<{len(vector)}f").unpack
        ranked = []
        for i in candidates:
            row = rows[i]
            similarity = sumprod(vector, unpack(row["embedding"]))
            coverage = sum(weights[t] for t in query_terms & coverage_sets[i]) / total
            lexical = sum(
                weights[t] * max(
                    1.0 if local_tf[i][t] else 0,
                    0.72 if title_tf[i][t] else 0,
                    min(0.82, 0.58 + 0.08 * log(body_tf[i][t])) if body_tf[i][t] else 0,
                )
                for t in query_terms
            ) / total
            dense = max(0.0, min(1.0, float(similarity)))
            if not coverage and dense < 0.39:
                continue
            # Heading-aware reranking boosts exact, rare question terms without
            # excluding semantic neighbors for full natural-language questions.
            score = 0.57 * dense + 0.29 * lexical + 0.14 * coverage
            ranked.append((score, row))
        ranked.sort(key=lambda hit: (-hit[0], hit[1]["doc_id"], hit[1]["section_id"]))
        return [
            {**{key: row[key] for key in row.keys() if key != "embedding"}, "score": round(score, 6)}
            for score, row in ranked[:limit]
        ]
