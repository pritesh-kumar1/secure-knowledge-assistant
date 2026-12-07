# Secure Knowledge Assistant

Ask questions about company documents through `POST /ask` or use the three retrieval tools from a Claude Desktop MCP connection. The REST assistant runs local Ollama embeddings and answer selection; it returns verbatim evidence with document and section citations, or `I don't know`.

## Run the public demo

Requires Docker with the Compose plugin and a Python 3.13 client environment. The first run downloads the application image dependencies and roughly 2 GB of model weights in addition to the Ollama image. On macOS, Docker runs Ollama on CPU unless you supply a separate supported inference setup.

```bash
docker compose up --build -d --wait
sh scripts/docker-key.sh general

python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.demo ask 'What time does reception open on weekdays?'
python -m scripts.demo sources
```

The app listens on `127.0.0.1:8000` by default. `SKA_PORT` changes the host port; set `SKA_DEMO_URL` to match for the demo client. If only the standalone `docker-compose` binary is installed, use it for the Compose commands; the key script detects it automatically. Stop with `docker compose down` to retain the model and application volumes.

If container builds cannot reach PyPI, put Linux wheels for the target architecture and Python 3.13 in `docker/wheels/`, then run `SKA_OFFLINE_BUILD=1 docker compose up --build -d --wait`. This only changes dependency installation; the first model download still needs registry access unless the Ollama volume already contains the models.

The three `demo_docs/` files are original fictional examples. To evaluate the private assessment documents, use local instructions below. Do not copy the assessment files or answer key into this public repository.

## API contract

Send `Authorization: Bearer <key>` and `Content-Type: application/json` to `POST /ask` with `{"question":"..."}`. API keys are issued by a service operator and map to `general`, `hr`, or `finance`. There is no request field that changes the caller's team.

- **200, supported:** `{ "answer": "...", "citations": [...] }`. Each citation has `doc_id`, `title`, `date`, `version`, `chapter` (nullable), `section`, and `section_id`.
- **200, unsupported:** `{"answer":"I don't know","citations":[]}`. The response is the same when no authorized evidence can answer the question.
- **401:** `{ "detail": "Unauthorized" }` for a missing, invalid, or revoked key.
- **422 / 503:** `{ "detail": "Invalid request" }` or `{ "detail": "Service unavailable" }`. A dependency failure is not an unsupported answer.

The local service exposes `/docs` and `/openapi.json`. The [Postman collection](postman/secure-knowledge.postman_collection.json) checks the API against the public fixture. Import it, set `generalKey` in your local environment to the value in `var/general.key`, and run it without reporting events to a shared workspace.

## Claude Desktop (MCP)

The Streamable HTTP endpoint is `/mcp`. Every HTTP request is authenticated independently. It exposes:

- `search_knowledge(query, limit=5)` — ranked sections from visible sources.
- `get_document_section(doc_id, section_id)` — one visible section, or the same not-found result for missing and inaccessible IDs.
- `list_sources()` — the authorized catalog of current documents.

The local stdio bridge makes the authenticated HTTP MCP server usable via Claude Desktop. In Claude Desktop's developer configuration, add this entry under `mcpServers`, replacing the paths with absolute paths:

```json
{
  "mcpServers": {
    "secure-knowledge-assistant": {
      "command": "/absolute/path/secure-knowledge-assistant/.venv/bin/python",
      "args": [
        "-m", "app.claude_bridge",
        "--url", "http://127.0.0.1:8000/mcp",
        "--key-file", "/absolute/path/secure-knowledge-assistant/var/general.key"
      ],
      "env": {
        "PYTHONPATH": "/absolute/path/secure-knowledge-assistant"
      }
    }
  }
}
```

Restart Claude Desktop and ask it to list the available knowledge sources. `python -m scripts.demo tools` checks the same stdio bridge with the official MCP SDK. Use the public demo corpus when connecting to Claude: even though the REST assistant runs locally, Claude may send tool output to its own model service.

## LangGraph flow

```mermaid
flowchart TD
    Start["Authenticated API request"] --> Route["Route question"]
    Route --> Search["Retrieve: team filter, vector search, rerank"]
    Route --> Abstain["I don't know"]
    Search --> Relevance["Build relevant evidence candidates"]
    Relevance --> Select["Ollama selects verbatim evidence IDs"]
    Select --> Verify["Verify IDs, excerpts, and citation metadata"]
    Verify --> Answer["Return answer and citations"]
    Relevance --> Retry["Rewrite once if evidence is insufficient"]
    Select --> Retry
    Verify --> Retry
    Retry --> Search
    Retry --> Abstain
    Select --> Abstain
    Verify --> Abstain
```

Markdown headings become chunks with team, date, revision, title, and stable section IDs. The index builder rejects conflicting ownership across revisions, keeps the latest current version, and atomically replaces the SQLite file. Search computes corpus statistics and scores only over rows in the authenticated scope. The model cannot invoke tools or choose a team; it selects IDs from authorized excerpts, and server code checks each selection against the stored text. This prevents invented text and citations, but relevant-looking evidence can still be selected incorrectly; see the evaluation.

The key store contains digests, not credentials. The audit log records timestamp, operation, authenticated team, outcome, and a keyed query fingerprint when applicable. It contains no question or passage text, document IDs from lookups, or raw keys. Set `SKA_AUDIT_SECRET` to a protected random secret if fingerprints need to be stable across service restarts. Keep the application volume and client key files private.

## Run tests and evaluate the private corpus

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q

export ASSESSMENT_DIR='/absolute/path/to/assessment'
# Run a local Ollama on port 11434, with these models available:
ollama pull all-minilm
ollama pull qwen2.5:3b

mkdir -p var
python -m app.ingest --docs "$ASSESSMENT_DIR/sample_docs" --db var/assessment-subsection.sqlite3
python -m app.ingest --docs "$ASSESSMENT_DIR/sample_docs" --db var/assessment-chapter.sqlite3 --mode chapter
python -m eval.run score --key "$ASSESSMENT_DIR/test_questions_all.md" \
  --db var/assessment-subsection.sqlite3 > var/assessment-score.json
python -m eval.run compare --key "$ASSESSMENT_DIR/test_questions_all.md" \
  --chapter-db var/assessment-chapter.sqlite3 \
  --subsection-db var/assessment-subsection.sqlite3 > var/assessment-comparison.json
python -m eval.verify_boundaries --db var/assessment-subsection.sqlite3 \
  --key "$ASSESSMENT_DIR/test_questions_all.md"
```

Set `SKA_OLLAMA_URL` to a different loopback Ollama origin if required. The runner parses the answer key separately; only questions and authorized source excerpts reach Ollama. Tests with injected models isolate application guarantees, while the evaluation measures the actual local models. See [evaluation results and methodology](docs/evaluation.md).

For manual API testing with an authorized private corpus, set `SKA_CORPUS_DIR` to the absolute `sample_docs` directory before bringing up Compose. Mount only the intended corpus, never the directory containing the answer key.
