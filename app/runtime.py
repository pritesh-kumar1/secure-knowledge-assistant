"""Wire repository and answer graph to the deployment-local Ollama service."""

import os
from pathlib import Path

from app.graph import KnowledgeGraph
from app.ollama import DEFAULT_CHAT_MODEL, OllamaClient, OllamaEmbedder, local_model
from app.retrieval import Repository


def build_runtime() -> tuple[Repository, KnowledgeGraph]:
    client = OllamaClient()
    repo = Repository(Path(os.environ.get("SKA_DB", "var/index.sqlite3")), OllamaEmbedder(client=client))
    model = local_model(os.environ.get("SKA_CHAT_MODEL", DEFAULT_CHAT_MODEL))
    graph = KnowledgeGraph(repo, client, model=model)
    return repo, graph
