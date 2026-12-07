"""Score the private assessment locally; print only redacted outcomes and counts."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Protocol

from eval.grading import Grade, grade_answer
from eval.key import Case, EvaluationInputError, Target, load_cases


ABSTENTION = "I don't know"
TEAMS = ("general", "hr", "finance")
MODES = ("score", "chapter", "subsection")
_CITATION_FIELDS = ("doc_id", "title", "version", "date", "chapter", "section", "section_id")


class RepositoryLike(Protocol):
    def search(self, team: str, query: str, limit: int = 5) -> list[dict]: ...


class GraphLike(Protocol):
    def answer(self, team: str, question: str) -> dict: ...


Reviewer = Callable[[Case, str, str, tuple[Mapping[str, object], ...]], bool | None]


@dataclass(frozen=True)
class ReviewedAnswer:
    response_sha256: str
    answer_pass: bool


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise EvaluationInputError("Duplicate key in review manifest.")
        result[key] = value
    return result


def load_reviews(path: str | Path) -> dict[str, dict[int, ReviewedAnswer]]:
    """Load optional private, response-bound answer-only decisions."""
    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_json)
    if not isinstance(data, dict) or not data.keys() <= set(MODES):
        raise EvaluationInputError("Review manifest must be keyed by score, chapter, or subsection.")
    result = {}
    for mode, decisions in data.items():
        if not isinstance(decisions, dict):
            raise EvaluationInputError("Each review phase must map case numbers to decisions.")
        result[mode] = {}
        minimum = 1 if mode == "score" else 15
        for number, item in decisions.items():
            if not re.fullmatch(r"[1-9]\d?", number) or not minimum <= int(number) <= 35:
                raise EvaluationInputError("Only answerable cases in the current phase are reviewable.")
            if (
                not isinstance(item, dict)
                or item.keys() != {"response_sha256", "answer_pass"}
                or not isinstance(item["response_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", item["response_sha256"])
                or type(item["answer_pass"]) is not bool
            ):
                raise EvaluationInputError("A review decision needs response_sha256 and boolean answer_pass.")
            result[mode][int(number)] = ReviewedAnswer(**item)
    return result


def response_fingerprint(
    case: Case,
    team: str,
    answer: str,
    citations: Sequence[Mapping[str, object]],
) -> str:
    """Fingerprint exactly what a local reviewer saw, bound to case, team and key."""
    value = [
        case.number, team, case.question, case.expected, answer,
        [{key: item.get(key) for key in _CITATION_FIELDS} for item in citations],
    ]
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True).encode()).hexdigest()


def _team(case: Case, any_team: str) -> str:
    if any_team not in TEAMS:
        raise EvaluationInputError("Invalid default team for cases marked any.")
    return any_team if case.team == "any" else case.team


def _answer(graph: GraphLike, case: Case, team: str) -> tuple[str, tuple[Mapping[str, object], ...]]:
    result = graph.answer(team, case.question)
    if not isinstance(result, Mapping):
        raise EvaluationInputError("Invalid answer result.")
    answer, citations = result.get("answer"), result.get("citations")
    if not isinstance(answer, str) or not isinstance(citations, list) or not all(
        isinstance(cite, Mapping)
        and all(cite.get(key) is None or isinstance(cite.get(key), str) for key in _CITATION_FIELDS)
        for cite in citations
    ):
        raise EvaluationInputError("Invalid answer or citation shape.")
    return answer, tuple(citations)


def _citation_coverage(
    groups: Sequence[Sequence[Target]],
    citations: Sequence[Mapping[str, object]],
    *,
    chapter: bool = False,
) -> list[bool]:
    return [any(target.matches(cite, chapter=chapter) for target in group for cite in citations)
            for group in groups]


def _case_result(
    case: Case,
    graph: GraphLike,
    *,
    team: str,
    review: ReviewedAnswer | None,
    reviewer: Reviewer | None,
    fingerprints: bool,
    handbook_groups: Sequence[Sequence[Target]] = (),
) -> dict:
    row: dict = {"q": case.number, "team": team}
    try:
        answer, citations = _answer(graph, case, team)
    except Exception:
        # Exceptions can include prompt excerpts; never render their text or traceback.
        return {**row, "status": "error", "reason": "assistant_call_or_response_error"}
    if case.expected is None:
        canonical = answer == ABSTENTION
        no_citations = not citations
        return {**row, "status": "pass" if canonical and no_citations else "fail",
                "canonical_abstention": canonical, "no_citations": no_citations}

    answer_grade = grade_answer(case.expected, answer, case.question, ABSTENTION)
    fingerprint = response_fingerprint(case, team, answer, citations) if review or fingerprints else None
    if fingerprints:
        row["response_sha256"] = fingerprint
    if review is not None:
        if fingerprint != review.response_sha256:
            row["review_status"] = "stale"
        else:
            answer_grade = Grade("pass" if review.answer_pass else "fail", "reviewed_manifest")
    if reviewer is not None and answer_grade.reason != "reviewed_manifest":
        try:
            reviewed = reviewer(case, team, answer, citations)
            if reviewed is not None and type(reviewed) is not bool:
                raise TypeError("Reviewer must return bool or None.")
        except Exception:
            return {**row, "status": "error", "reason": "reviewer_error"}
        if reviewed is not None:
            answer_grade = Grade("pass" if reviewed else "fail", "reviewed_callback")
    covered = _citation_coverage(case.citations, citations)
    expected_only = all(
        any(target.matches(cite) for group in case.citations for target in group)
        for cite in citations
    )
    citation_pass = bool(covered) and all(covered)
    if answer_grade.status == "fail" or not citation_pass:
        status = "fail"
    else:
        status = answer_grade.status
    row.update(status=status, answer_status=answer_grade.status, answer_reason=answer_grade.reason,
               citation_correct=citation_pass, citation_groups_covered=sum(covered),
               citation_groups_required=len(covered), unexpected_citation=not expected_only)
    if handbook_groups:
        row["subsection_citation_correct"] = all(_citation_coverage(handbook_groups, citations))
    return row


def _summary(rows: Sequence[dict]) -> dict:
    statuses = {status: sum(row.get("status") == status for row in rows)
                for status in ("pass", "fail", "review", "error")}
    return {"total": len(rows), **statuses}


def evaluate(
    cases: Sequence[Case],
    graph: GraphLike,
    *,
    any_team: str = "general",
    reviews: Mapping[int, ReviewedAnswer] | None = None,
    reviewer: Reviewer | None = None,
    fingerprints: bool = False,
) -> dict:
    """Run the answer/citation and strict abstention suites in-process."""
    rows = [
        _case_result(case, graph, team=_team(case, any_team), review=(reviews or {}).get(case.number),
                     reviewer=reviewer, fingerprints=fingerprints)
        for case in cases
    ]
    answerable = [row for case, row in zip(cases, rows, strict=True) if case.expected is not None]
    abstentions = [row for case, row in zip(cases, rows, strict=True) if case.expected is None]
    return {
        "mode": "score",
        "any_team": any_team,
        "overall": _summary(rows),
        "answerable": {
            **_summary(answerable),
            "answer_pass": sum(row.get("answer_status") == "pass" for row in answerable),
            "answer_review": sum(row.get("answer_status") == "review" for row in answerable),
            "citation_pass": sum(row.get("citation_correct") is True for row in answerable),
            "answer_and_expected_citations_only": sum(
                row["status"] == "pass" and not row.get("unexpected_citation") for row in answerable
            ),
            "stale_reviews": sum(row.get("review_status") == "stale" for row in answerable),
        },
        "abstentions": {
            **_summary(abstentions),
            # Same single string and no citations: not merely equivalent refusals.
            "identical_canonical": all(row["status"] == "pass" for row in abstentions)
            if abstentions else None,
        },
        "cases": rows,
    }


def _rate(rows: Sequence[dict], field: str) -> dict:
    observed = [row[field] for row in rows if type(row.get(field)) is bool]
    matches = sum(observed)
    return {
        "matched": matches, "observed": len(observed), "total": len(rows),
        "rate": matches / len(rows) if len(observed) == len(rows) and rows else None,
    }


def _compare_mode(
    mode: str,
    cases: Sequence[Case],
    repository: RepositoryLike,
    graph: GraphLike,
    *,
    any_team: str,
    reviews: Mapping[int, ReviewedAnswer],
    reviewer: Reviewer | None,
    fingerprints: bool,
) -> dict:
    rows = []
    for case in cases:
        groups = [tuple(target for target in group if target.subsection) for group in case.citations]
        groups = [group for group in groups if group]
        if not groups:
            raise EvaluationInputError(f"Missing handbook targets for Q{case.number}.")
        team = _team(case, any_team)
        row = _case_result(case, graph, team=team, review=reviews.get(case.number),
                           reviewer=reviewer, fingerprints=fingerprints, handbook_groups=groups)
        try:
            top = repository.search(team, case.question, limit=5)
            if not isinstance(top, list) or not all(isinstance(item, Mapping) for item in top[:5]):
                raise EvaluationInputError("Invalid retrieval result.")
            top = top[:5]
            chapters = _citation_coverage(groups, top, chapter=True)
            subsections = _citation_coverage(groups, top)
            granularity = chapters if mode == "chapter" else subsections
            row.update(hit_at_5=any(granularity), full_hit_at_5=all(granularity),
                       chapter_hit_at_5=any(chapters), subsection_hit_at_5=any(subsections))
        except Exception:
            row.update(hit_at_5=None, full_hit_at_5=None, chapter_hit_at_5=None,
                       subsection_hit_at_5=None, retrieval_error=True)
        rows.append(row)
    return {
        "hit_target": mode,
        **_summary(rows),
        "retrieval_errors": sum(row.get("retrieval_error") is True for row in rows),
        "metrics": {field: _rate(rows, field) for field in (
            "hit_at_5", "full_hit_at_5", "chapter_hit_at_5", "subsection_hit_at_5",
            "subsection_citation_correct",
        )},
        "cases": rows,
    }


def compare(
    cases: Sequence[Case],
    chapter_repository: RepositoryLike,
    chapter_graph: GraphLike,
    subsection_repository: RepositoryLike,
    subsection_graph: GraphLike,
    *,
    any_team: str = "general",
    reviews: Mapping[str, Mapping[int, ReviewedAnswer]] | None = None,
    reviewer: Reviewer | None = None,
    fingerprints: bool = False,
) -> dict:
    """Compare Q15–Q35 at rank five and require exact handbook subsection citations."""
    selected = [case for case in cases if 15 <= case.number <= 35]
    if [case.number for case in selected] != list(range(15, 36)):
        raise EvaluationInputError("Comparison requires exactly Q15–Q35 in order.")
    return {
        "mode": "compare", "any_team": any_team,
        "chapter": _compare_mode(
            "chapter", selected, chapter_repository, chapter_graph, any_team=any_team,
            reviews=(reviews or {}).get("chapter", {}), reviewer=reviewer, fingerprints=fingerprints,
        ),
        "subsection": _compare_mode(
            "subsection", selected, subsection_repository, subsection_graph, any_team=any_team,
            reviews=(reviews or {}).get("subsection", {}), reviewer=reviewer, fingerprints=fingerprints,
        ),
    }


def _inspect_database(path: Path, expected_mode: str) -> tuple[str, int, tuple]:
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            settings = dict(db.execute("SELECT key, value FROM settings"))
            sources = tuple(db.execute("SELECT team, doc_id, version, date FROM documents ORDER BY team, doc_id"))
        if settings["mode"] != expected_mode:
            raise EvaluationInputError(f"The {expected_mode} index has the wrong chunking mode.")
        return settings["embed_model"], int(settings["dimension"]), sources
    except (sqlite3.Error, KeyError, ValueError, OSError) as exc:
        if isinstance(exc, EvaluationInputError):
            raise
        raise EvaluationInputError(f"Could not validate the {expected_mode} index.") from None


def _build_runtime(path: Path) -> tuple[RepositoryLike, GraphLike]:
    from app.graph import KnowledgeGraph
    from app.ollama import DEFAULT_CHAT_MODEL, OllamaClient, OllamaEmbedder
    from app.retrieval import Repository

    client = OllamaClient()
    repo = Repository(path, OllamaEmbedder(client=client))
    if not repo.ready():
        raise EvaluationInputError("Index and configured local embedding model do not match.")
    return repo, KnowledgeGraph(repo, client, model=os.getenv("SKA_CHAT_MODEL", DEFAULT_CHAT_MODEL))


def _parser() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--key", "--answer-key", type=Path, required=True,
                        help="External Markdown assessment key; never indexed or sent to the model.")
    parent.add_argument("--sources", type=Path, help="Local headings directory (default: sample_docs next to key).")
    parent.add_argument("--any-team", choices=TEAMS, default="general",
                        help="Use one team consistently for cases marked any (default: general).")
    parent.add_argument("--reviews", type=Path, help="Private JSON answer-grade overrides.")
    parent.add_argument("--review-fingerprints", action="store_true",
                        help="Include response fingerprints for private review; no raw text.")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", parents=[parent], help="Score Q1–Q44.")
    score.add_argument("--db", type=Path, default=Path(os.getenv("SKA_DB", "var/index.sqlite3")))
    study = commands.add_parser("compare", parents=[parent], help="Compare chunking on Q15–Q35.")
    study.add_argument("--chapter-db", required=True, type=Path)
    study.add_argument("--subsection-db", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cases = load_cases(args.key, args.sources)
        reviews = load_reviews(args.reviews) if args.reviews else {}
        options = {"any_team": args.any_team, "fingerprints": args.review_fingerprints}
        if args.command == "score":
            _, graph = _build_runtime(args.db)
            report = evaluate(cases, graph, reviews=reviews.get("score"), **options)
            errors = report["overall"]["error"]
        else:
            if args.chapter_db.resolve() == args.subsection_db.resolve():
                raise EvaluationInputError("Provide separate chapter and subsection indexes.")
            chapter_settings = _inspect_database(args.chapter_db, "chapter")
            subsection_settings = _inspect_database(args.subsection_db, "subsection")
            if chapter_settings != subsection_settings:
                raise EvaluationInputError("Indexes must use the same source revisions and embedding configuration.")
            chapter_repo, chapter_graph = _build_runtime(args.chapter_db)
            subsection_repo, subsection_graph = _build_runtime(args.subsection_db)
            report = compare(cases, chapter_repo, chapter_graph, subsection_repo, subsection_graph,
                             reviews=reviews, **options)
            errors = sum(report[mode]["error"] + report[mode]["retrieval_errors"]
                         for mode in ("chapter", "subsection"))
    except EvaluationInputError as exc:
        print(f"Evaluation setup failed: {exc}", file=sys.stderr)
        return 2
    except (OSError, sqlite3.Error, ImportError, ValueError):
        print("Evaluation setup failed: check the local key, index, runtime dependencies, and model configuration.",
              file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
