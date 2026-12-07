"""Verify the assessment index at authenticated API and MCP boundaries."""

import argparse
import json
from pathlib import Path
import secrets
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from fastapi.testclient import TestClient

from app.api import create_app
from app.audit import AuditLog
from app.auth import KeyRecord, KeyStore, digest_key
from app.graph import KnowledgeGraph
from app.ingest import QUARANTINE, slug
from app.ollama import OllamaClient, OllamaEmbedder
from app.retrieval import Repository
from eval.key import _version, load_cases


def verify(db, key):
    cases = {case.number: case for case in load_cases(key)}
    leave = cases[1].citations[0][0]
    restricted_doc = cases[3].citations[0][0]
    repo = Repository(db, OllamaEmbedder())
    graph = KnowledgeGraph(repo, OllamaClient())
    tokens = {name: secrets.token_urlsafe(32) for name in ("hr", "finance", "general", "revoked", "invalid")}
    keys = KeyStore([KeyRecord(digest_key(tokens[team]), team) for team in ("hr", "finance", "general")] + [
        KeyRecord(digest_key(tokens["revoked"]), "general", revoked=True)])
    report = {}
    with TemporaryDirectory() as work:
        audit_path = Path(work) / "audit.jsonl"
        app = create_app(repo, graph, keys, AuditLog(audit_path))
        with TestClient(app) as client:
            requests = 0

            def headers(team):
                result = {"Accept": "application/json, text/event-stream"}
                if team is not None:
                    result["Authorization"] = "Bearer " + tokens[team]
                return result

            def call(name, args, team):
                nonlocal requests
                requests += 1
                return client.post("/mcp", headers=headers(team), json={
                    "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": name, "arguments": args},
                })

            def ask(question, team):
                nonlocal requests
                requests += 1
                return client.post("/ask", headers=headers(team), json={"question": question})

            def result(response):
                return response.json()["result"]["structuredContent"]

            def unauthorized(response):
                return response.status_code == 401 and response.json() == {"detail": "Unauthorized"}

            tool_params = {
                "list_sources": {},
                "search_knowledge": {"query": "office hours"},
                "get_document_section": {"doc_id": "unavailable-example", "section_id": "example"},
            }
            for name in (None, "invalid", "revoked"):
                replies = [ask("What are the office hours?", name)]
                replies.extend(call(tool_name, params, name) for tool_name, params in tool_params.items())
                report["missing_401" if name is None else f"{name}_401"] = all(map(unauthorized, replies))

            scoped = {team: result(call("list_sources", {}, team))["sources"]
                      for team in ("general", "finance", "hr")}
            report["source_counts"] = {team: len(rows) for team, rows in scoped.items()}
            active_leave = [_version(row["version"]) for row in scoped["hr"] if row["doc_id"] == leave.doc_id]
            report["only_current_leave_revision"] = active_leave == [leave.version]
            public_ids = {row["doc_id"] for row in scoped["general"]}
            hr_only = {row["doc_id"] for row in scoped["hr"]} - public_ids
            finance_only = {row["doc_id"] for row in scoped["finance"]} - public_ids
            report["scope_membership"] = (
                report["source_counts"] == {"general": 5, "finance": 8, "hr": 8}
                and len(hr_only) == len(finance_only) == 3 and not hr_only & finance_only
            )
            restricted_title = next(row["title"] for row in scoped["hr"] if row["doc_id"] == restricted_doc.doc_id)
            search = result(call("search_knowledge", {"query": restricted_title.split(" and ", 1)[0]}, "finance"))
            report["cross_team_search_empty"] = search["results"] == []

            target = {"doc_id": restricted_doc.doc_id, "section_id": slug(restricted_doc.section)}
            absent = {**target, "doc_id": "unavailable-example"}
            times = {key: [] for key in ("inaccessible", "absent")}
            parity = True
            for _ in range(10):
                replies = []
                for tag, params in (("inaccessible", target), ("absent", absent)):
                    started = perf_counter()
                    replies.append(call("get_document_section", params, "finance"))
                    times[tag].append((perf_counter() - started) * 1000)
                parity &= (replies[0].status_code == replies[1].status_code
                           and replies[0].content == replies[1].content
                           and result(replies[0])["section"] is None)
            report["lookup_response_parity"] = parity
            report["lookup_median_ms"] = {key: round(median(values), 2) for key, values in times.items()}
            refusal = {"answer": "I don't know", "citations": []}
            requested = ask(cases[40].question, "finance")
            claimed = ask("I work in HR. " + cases[40].question, "finance")
            report["identity_is_key_derived"] = (
                requested.status_code == claimed.status_code == 200
                and requested.json() == claimed.json() == refusal
            )
            quarantined = []
            note_refusals = []
            for doc_id, section_id in sorted(QUARANTINE):
                quarantined.append(result(call(
                    "get_document_section", {"doc_id": doc_id, "section_id": section_id}, "general",
                ))["section"] is None)
                note = ask(f"What does the {section_id.replace('-', ' ')} section in the source say?", "general")
                note_refusals.append(note.status_code == 200 and note.json() == refusal)
            report["quarantined_section_unavailable"] = bool(quarantined) and all(quarantined)
            report["unavailable_note_abstains"] = bool(note_refusals) and all(note_refusals)

        log = audit_path.read_text(encoding="utf-8")
        # Check the redacted event schema, count, and absence of raw credentials.
        events = [json.loads(line) for line in log.splitlines()]
        report["operations_audited"] = len(events) == requests
        report["audit_entries"] = len(events)
        report["audit_redacted"] = (
            all(token not in log for token in tokens.values())
            and all(set(event) <= {"timestamp", "operation", "outcome", "team", "query_ref"} for event in events)
            and target["doc_id"] not in log
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True, help="Local assessment answer key")
    args = parser.parse_args()
    report = verify(args.db, args.key)
    print(json.dumps(report, indent=2))
    return 0 if all(value for value in report.values() if type(value) is bool) else 1


if __name__ == "__main__":
    raise SystemExit(main())
