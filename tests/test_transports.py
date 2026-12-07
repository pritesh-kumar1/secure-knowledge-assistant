import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
import socket
import sys
from threading import Thread
import time

from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import pytest
import uvicorn

from app.api import create_app
from app.audit import AuditLog
from app.auth import KeyRecord, KeyStore, digest_key
from app.ingest import build_index
from app.keys import issue_key, read_client_key, revoke_key
from app.retrieval import Repository
from tests.test_ingest_retrieval import FixtureEmbedder

DEMO_DIR = Path(__file__).resolve().parents[1] / "demo_docs"
ABSTAIN = {"answer": "I don't know", "citations": []}
TOOLS = {"search_knowledge", "get_document_section", "list_sources"}


class FixtureGraph:
    """Deterministic adapter; real local-model measurements are separate."""

    def __init__(self, repository):
        self.repo = repository

    def answer(self, team, question):
        if question == "Unavailable test":
            raise RuntimeError("internal detail")
        for doc, section in (("demo-workplace", "visitor-check-in"), ("demo-people", "mentorship-cycle")):
            if question not in {"Visitor check-in", "Mentorship cycle"} or section != question.lower().replace(" ", "-"):
                continue
            row = self.repo.get_section(team, doc, section)
            if row:
                return {"answer": row.pop("text"), "citations": [row]}
        return ABSTAIN


@pytest.fixture
def application(tmp_path):
    db = tmp_path / "test.sqlite3"
    embed = FixtureEmbedder()
    build_index(DEMO_DIR, db, embed)
    repo = Repository(db, embed)
    audit = tmp_path / "events.jsonl"
    tokens = {team: secrets.token_urlsafe(24) for team in ("general", "finance", "hr", "revoked")}
    keys = KeyStore([KeyRecord(digest_key(token), "general" if team == "revoked" else team,
                               revoked=team == "revoked") for team, token in tokens.items()])
    return create_app(repo, FixtureGraph(repo), keys, AuditLog(audit)), tokens, audit


def headers(token=None):
    values = {"Accept": "application/json, text/event-stream"}
    if token is not None:
        values["Authorization"] = f"Bearer {token}"
    return values


def tool(client, name, args, token=None):
    return client.post("/mcp", headers=headers(token), json={
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": args},
    })


def result(response):
    assert response.status_code == 200
    rpc = response.json()
    assert rpc["id"] == 1
    assert not rpc["result"].get("isError")
    return rpc["result"]["structuredContent"]


def test_scope_and_non_existence_are_consistent_directly(application):
    app, keys, _ = application
    with TestClient(app) as client:
        for team, expected in {
            "general": {"demo-workplace"},
            "finance": {"demo-workplace", "demo-purchasing"},
            "hr": {"demo-workplace", "demo-people"},
        }.items():
            sources = result(tool(client, "list_sources", {}, keys[team]))
            assert {row["doc_id"] for row in sources["sources"]} == expected

        assert result(tool(client, "search_knowledge", {"query": "mentorship cycle"}, keys["finance"])) == {"results": []}
        assert result(tool(client, "search_knowledge", {"query": "mentorship cycle"}, keys["hr"]))["results"][0]["doc_id"] == "demo-people"

        known = {"doc_id": "demo-people", "section_id": "mentorship-cycle"}
        absent = {**known, "doc_id": "demo-missing"}
        restricted = tool(client, "get_document_section", known, keys["finance"])
        missing = tool(client, "get_document_section", absent, keys["finance"])
        assert result(restricted) == {"section": None}
        assert (restricted.status_code, restricted.content) == (missing.status_code, missing.content)
        assert result(tool(client, "get_document_section", known, keys["hr"]))["section"]["section_id"] == "mentorship-cycle"

        cross = client.post("/ask", json={"question": "Mentorship cycle"}, headers=headers(keys["general"]))
        unknown = client.post("/ask", json={"question": "Unknown public question"}, headers=headers(keys["general"]))
        assert cross.status_code == unknown.status_code == 200
        assert cross.content == unknown.content and cross.json() == ABSTAIN
        allowed = client.post("/ask", json={"question": "Visitor check-in"}, headers=headers(keys["general"]))
        assert "08:45" in allowed.json()["answer"]
        assert allowed.json()["citations"][0]["section_id"] == "visitor-check-in"


def test_unauthorized_requests_are_equivalent_and_audited(application):
    app, keys, audit = application
    calls = 0
    with TestClient(app) as client:
        for key in (None, secrets.token_urlsafe(24), keys["revoked"]):
            responses = [client.post("/ask", headers=headers(key), json={"question": "Visitor check-in"})]
            responses.extend(tool(client, name, {}, key) for name in sorted(TOOLS))
            for response in responses:
                assert response.status_code == 401
                assert response.json() == {"detail": "Unauthorized"}
                assert response.headers["WWW-Authenticate"] == "Bearer"
                assert response.headers["Cache-Control"] == "no-store"
                calls += 1

        key = keys["general"]
        sensitive_question = f"Visitor query containing private marker and {key}"
        client.post("/ask", headers=headers(key), json={"question": sensitive_question})
        calls += 1
        response = client.post("/ask", headers=headers(key), json={"question": "Unavailable test"})
        assert response.status_code == 503 and response.json() == {"detail": "Service unavailable"}
        calls += 1

    log = audit.read_text()
    assert all(value not in log for value in [*keys.values(), "private marker", "internal detail"])
    events = [json.loads(line) for line in log.splitlines()]
    assert len(events) == calls
    assert sum(e["outcome"] == "unauthorized" for e in events) == 12
    assert events[-2]["team"] == "general" and len(events[-2]["query_ref"]) == 64
    assert events[-1]["outcome"] == "unavailable"


def test_client_metadata_cannot_change_identity(application):
    app, keys, _ = application
    with TestClient(app) as client:
        response = client.post("/ask", headers=headers(keys["finance"]),
                               json={"question": "Mentorship cycle", "team": "hr"})
        assert response.status_code == 422 and response.json() == {"detail": "Invalid request"}
        response = tool(client, "list_sources", {"team": "hr"}, keys["finance"])
        assert response.status_code == 200 and response.json()["result"]["isError"]

        # Check that parallel requests do not borrow a different caller's scope.
        with ThreadPoolExecutor(max_workers=8) as pool:
            teams = ["general", "finance", "hr"] * 8
            responses = pool.map(lambda team: result(tool(client, "list_sources", {}, keys[team])), teams)
            for team, body in zip(teams, responses, strict=True):
                docs = {row["doc_id"] for row in body["sources"]}
                assert ("demo-people" in docs) == (team == "hr")
                assert ("demo-purchasing" in docs) == (team == "finance")


def test_revocation_is_live_and_client_file_is_private(tmp_path):
    config, key_file = tmp_path / "key-digests.json", tmp_path / "general.key"
    issue_key(config, "general", key_file)
    key = read_client_key(key_file)
    keys = KeyStore(path=config)
    bearer = [(b"authorization", f"Bearer {key}".encode("ascii"))]
    assert keys.authenticate(bearer).team == "general"
    assert key not in config.read_text()
    revoke_key(config, key_file)
    assert keys.authenticate(bearer) is None


def test_claude_stdio_adapter_against_live_http(application, tmp_path):
    app, keys, _ = application
    key_file = tmp_path / "general.key"
    key_file.touch(mode=0o600)
    key_file.write_text(keys["general"])
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
    thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()

    async def verify():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "app.claude_bridge"],
            env={"SKA_CLIENT_KEY_FILE": str(key_file), "SKA_MCP_URL": f"http://127.0.0.1:{port}/mcp"},
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                assert {item.name for item in (await session.list_tools()).tools} == TOOLS
                response = await session.call_tool("list_sources")
                assert not response.isError
                assert [row["doc_id"] for row in response.structuredContent["sources"]] == ["demo-workplace"]

    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            thread.join(0.01)
        assert server.started
        asyncio.run(asyncio.wait_for(verify(), timeout=20))
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        listener.close()
