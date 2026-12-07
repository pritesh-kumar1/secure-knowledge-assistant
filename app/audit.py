"""Privacy-minimizing operational audit events (JSON Lines)."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

AUDIT_LOG_ENV = "SKA_AUDIT_LOG"
AUDIT_SECRET_ENV = "SKA_AUDIT_SECRET"
_OPERATIONS = frozenset(
    {"answer", "mcp.request", "mcp.tool_call", "search_knowledge", "get_document_section", "list_sources"}
)
_OUTCOMES = frozenset({"ok", "abstained", "not_found", "unauthorized", "invalid", "unavailable"})
_PUBLIC_ROLES = frozenset({"general", "finance", "hr"})


class AuditLog:
    def __init__(self, path: str | Path | None = None, *, secret: bytes | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._secret = secret if secret else secrets.token_bytes(32)

    @classmethod
    def from_env(cls) -> AuditLog:
        secret = os.environ.get(AUDIT_SECRET_ENV)
        return cls(os.environ.get(AUDIT_LOG_ENV) or None, secret=secret.encode() if secret else None)

    def record(
        self, operation: str, outcome: str, *, query: str | None = None, team: str | None = None
    ) -> None:
        event = {
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "operation": operation if operation in _OPERATIONS else "mcp.request",
            "outcome": outcome if outcome in _OUTCOMES else "unavailable",
        }
        # These are the app's public access classes, not identities or arbitrary team names.
        if team in _PUBLIC_ROLES:
            event["team"] = team
        if query is not None:
            event["query_ref"] = hmac.new(
                self._secret, query.encode("utf-8", errors="surrogatepass"), hashlib.sha256
            ).hexdigest()
        line = json.dumps(event, separators=(",", ":"), ensure_ascii=True) + "\n"
        if self._path is not None:
            try:
                fd = os.open(
                    self._path,
                    os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK,
                    0o600,
                )
                try:
                    data = line.encode("ascii")
                    if os.write(fd, data) != len(data):
                        raise OSError("Incomplete audit write")
                    return
                finally:
                    os.close(fd)
            except OSError:
                # The fallback event is equally redacted and still reaches service logs.
                pass
        print(line, end="", file=sys.stderr, flush=True)


@dataclass(slots=True)
class AuditCall:
    operation: str | None = None
    outcome: str | None = None
    query: str | None = None
