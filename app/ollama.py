"""Minimal client for the deployment-local Ollama service."""

import json
import math
import os
import re
from http.client import HTTPException
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_EMBED_MODEL = "all-minilm"
DEFAULT_CHAT_MODEL = "qwen2.5:3b"
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "ollama"})
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024


class OllamaUnavailable(RuntimeError):
    """The local service failed; callers should translate this to a generic 503."""


class InvalidModelOutput(ValueError):
    """The chat request succeeded but did not produce usable structured output."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _validate_local_url(value: str) -> str:
    if not value or any(char.isspace() or ord(char) < 32 for char in value):
        raise ValueError("SKA_OLLAMA_URL must be a local Ollama origin")
    try:
        parts = urlsplit(value)
        hostname, port = parts.hostname, parts.port
        authority = "[::1]" if hostname == "::1" else hostname
        if port is not None:
            authority = f"{authority}:{port}"
        allowed = (
            parts.scheme in {"http", "https"}
            and hostname in _LOCAL_HOSTS
            and port != 0
            and parts.netloc.lower() == authority
            and parts.path in {"", "/"}
            and not any(char in value for char in "\\?#")
        )
    except ValueError:
        allowed = False
    if not allowed:
        raise ValueError("SKA_OLLAMA_URL must be a local Ollama origin")
    return f"{parts.scheme}://{authority}"


def local_model(model: str) -> str:
    """Reject explicit cloud model selectors; the local daemon also disables cloud."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/-]*(?::[a-zA-Z0-9_.-]+)?", model) or re.search(
        r"(?:^|[:-])cloud(?:$|[-.:/])", model, re.I
    ):
        raise ValueError("An installed local Ollama model is required")
    return model


def _unique_json_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _reject_json_constant(value):
    raise ValueError("invalid JSON constant")


class OllamaClient:
    def __init__(self, base_url: str | None = None, *, timeout: float = 120):
        self.base_url = _validate_local_url(
            base_url if base_url is not None else os.environ.get("SKA_OLLAMA_URL", DEFAULT_OLLAMA_URL)
        )
        self.timeout = timeout
        # Service configuration is the only egress path; neither environment
        # proxies nor redirects may forward document text elsewhere.
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())

    def _post(self, path: str, payload: dict) -> bytes:
        # Revalidate before sending if a caller has changed the client config.
        request = Request(
            _validate_local_url(self.base_url) + path,
            data=json.dumps(payload, allow_nan=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                # The standard opener handles non-2xx errors; disallow redirects
                # and any unexpected envelope before data reaches the caller.
                if response.status != 200:
                    raise OllamaUnavailable("Local Ollama service unavailable")
                data = response.read(_MAX_RESPONSE_BYTES + 1)
                if len(data) > _MAX_RESPONSE_BYTES:
                    raise OllamaUnavailable("Local Ollama response is too large")
                return data
        except (URLError, OSError, EOFError, HTTPException):
            raise OllamaUnavailable("Local Ollama service unavailable") from None

    def chat(self, model: str, messages: list[dict[str, str]], schema: dict):
        data = self._post(
            "/api/chat",
            {
                "model": local_model(model),
                "messages": messages,
                "format": schema,
                "stream": False,
                "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 128},
            },
        )
        try:
            payload = json.loads(data, object_pairs_hook=_unique_json_object)
            if not isinstance(payload, dict) or payload.get("done") is not True:
                raise ValueError("incomplete chat response")
            if payload.get("done_reason") not in {None, "stop"}:
                raise ValueError("chat response did not stop normally")
            message = payload.get("message")
            if not isinstance(message, dict) or message.get("role") != "assistant":
                raise ValueError("unexpected chat message")
            if message.get("tool_calls"):
                raise ValueError("unexpected chat tool call")
            content = message.get("content")
            if not isinstance(content, str) or not content or len(content) > 4096:
                raise ValueError("invalid structured chat content")
            return json.loads(
                content,
                object_pairs_hook=_unique_json_object,
                parse_constant=_reject_json_constant,
            )
        except (TypeError, ValueError, RecursionError):
            raise InvalidModelOutput("Invalid structured Ollama response") from None

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        data = self._post(
            "/api/embed",
            {"model": local_model(model), "input": texts, "truncate": True},
        )
        try:
            payload = json.loads(data)
            vectors = payload["embeddings"]
            if not isinstance(vectors, list) or len(vectors) != len(texts):
                raise ValueError("embedding count mismatch")
            dimensions = None
            for vector in vectors:
                if not isinstance(vector, list) or not vector:
                    raise ValueError("empty embedding")
                if dimensions is None:
                    dimensions = len(vector)
                if len(vector) != dimensions or not all(
                    type(value) in {int, float} and math.isfinite(value) for value in vector
                ):
                    raise ValueError("invalid embedding values")
            return [[float(value) for value in vector] for vector in vectors]
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
            raise OllamaUnavailable("Invalid local Ollama embeddings") from None


class OllamaEmbedder:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        client: OllamaClient | None = None,
    ):
        self.model = local_model(
            model if model is not None else os.environ.get("SKA_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        )
        self.client = client if client is not None else OllamaClient(base_url)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.client.embed(self.model, texts)
