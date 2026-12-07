import json

import pytest

from app.graph import KnowledgeGraph
from app.ollama import OllamaUnavailable

SECTION = {
    "doc_id": "demo-workplace",
    "title": "Workplace Guide",
    "version": "1.0",
    "date": "2026-03-04",
    "chapter": None,
    "section": "Visitor Check-in",
    "section_id": "visitor-check-in",
    "text": "Reception opens at 08:45 on weekdays.",
    "score": 0.9,
}


class FixtureRepository:
    def __init__(self, hits):
        self.hits = iter(hits)
        self.calls = []

    def search(self, team, query, limit=5):
        self.calls.append((team, query))
        return next(self.hits, [])


class Selector:
    def __init__(self, choose):
        self.choose = choose
        self.calls = 0

    def chat(self, model, messages, schema):
        self.calls += 1
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        payload = json.loads(messages[1]["content"])
        return self.choose(payload)


def select_first(payload):
    return {"status": "supported", "evidence": [payload["evidence"][0]["excerpts"][0]["id"]]}


def test_rewrite_once_keeps_same_principal_and_cites_exact_text():
    repo = FixtureRepository([[], [SECTION]])
    selector = Selector(select_first)
    graph = KnowledgeGraph(repo, selector)
    answer = graph.answer("finance", "What time does reception open?")
    assert answer["answer"] == SECTION["text"]
    assert answer["citations"] == [{k: v for k, v in SECTION.items() if k not in {"text", "score"}}]
    assert len(repo.calls) == 2 and repo.calls[0][1] != repo.calls[1][1]
    assert {team for team, _ in repo.calls} == {"finance"}
    assert selector.calls == 1


def test_no_results_abstains_after_at_most_two_searches():
    repo = FixtureRepository([[], []])
    selector = Selector(select_first)
    assert KnowledgeGraph(repo, selector).answer("general", "How many meters is the footpath?") == {
        "answer": "I don't know", "citations": [],
    }
    assert len(repo.calls) == 2 and selector.calls == 0


def test_unrecognized_evidence_id_cannot_be_rendered():
    repo = FixtureRepository([[SECTION]])
    selector = Selector(lambda _: {"status": "supported", "evidence": ["missing"]})
    assert KnowledgeGraph(repo, selector).answer("general", "What time does reception open?") == {
        "answer": "I don't know", "citations": [],
    }


def test_model_transport_failure_is_not_an_abstention():
    def fail(_):
        raise OllamaUnavailable("Example local service failure")

    with pytest.raises(OllamaUnavailable):
        KnowledgeGraph(FixtureRepository([[SECTION]]), Selector(fail)).answer(
            "general", "What time does reception open?"
        )


def test_related_content_cannot_answer_a_question_about_a_missing_named_section():
    repo = FixtureRepository([[SECTION], [SECTION]])
    selector = Selector(select_first)
    graph = KnowledgeGraph(repo, selector)
    assert graph.answer("general", "What does the Visitor Safety note in the Workplace Guide say?") == {
        "answer": "I don't know", "citations": [],
    }
    assert selector.calls == 0


def test_hidden_comment_is_not_sent_to_the_selector():
    section = {**SECTION, "text": "<!-- Internal editorial marker. -->\n" + SECTION["text"]}

    def select(payload):
        assert "Internal editorial marker" not in repr(payload)
        return select_first(payload)

    result = KnowledgeGraph(FixtureRepository([[section]]), Selector(select)).answer(
        "general", "What time does reception open?"
    )
    assert result["answer"] == SECTION["text"]
