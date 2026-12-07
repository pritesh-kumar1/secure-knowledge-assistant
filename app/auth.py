"""Shared, request-scoped Bearer authentication for REST and MCP."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

KEYS_FILE_ENV = "SKA_KEYS_FILE"
_DIGEST = re.compile(r"[a-f0-9]{64}", re.ASCII)
_BEARER = re.compile(rb"(?i:Bearer) +([A-Za-z0-9._~+/-]+=*)", re.ASCII)
_MAX_TOKEN_BYTES = 512
_MAX_CONFIG_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class Principal:
    team: str


@dataclass(frozen=True, slots=True)
class KeyRecord:
    sha256: str
    team: str
    revoked: bool = False


def digest_key(token: str | bytes) -> str:
    """Hash a high-entropy Bearer key. Production keys are generated, never chosen."""
    return hashlib.sha256(token.encode("ascii") if isinstance(token, str) else token).hexdigest()


def read_key_records(path: Path) -> tuple[KeyRecord, ...]:
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Invalid key configuration")
        payload = stream.read(_MAX_CONFIG_BYTES + 1)
    if len(payload) > _MAX_CONFIG_BYTES:
        raise ValueError("Invalid key configuration")
    data = json.loads(payload)
    if not isinstance(data, dict) or set(data) != {"keys"} or not isinstance(data["keys"], list):
        raise ValueError("Invalid key configuration")
    records: list[KeyRecord] = []
    seen: set[str] = set()
    for item in data["keys"]:
        if not isinstance(item, dict) or set(item) - {"sha256", "team", "revoked"}:
            raise ValueError("Invalid key configuration")
        digest, team, revoked = item.get("sha256"), item.get("team"), item.get("revoked", False)
        if (
            not isinstance(digest, str)
            or not _DIGEST.fullmatch(digest)
            or digest in seen
            or not isinstance(team, str)
            or not team
            or team != team.strip()
            or len(team) > 128
            or type(revoked) is not bool
        ):
            raise ValueError("Invalid key configuration")
        records.append(KeyRecord(digest, team, revoked))
        seen.add(digest)
    return tuple(records)


class KeyStore:
    """Authenticate against immutable injected records or a reload-on-request file."""

    def __init__(
        self, records: Sequence[KeyRecord] = (), *, path: str | Path | None = None
    ) -> None:
        if records and path is not None:
            raise ValueError("Choose either in-memory or file-based keys")
        self._records = tuple(records)
        self._path = Path(path) if path is not None else None

    @classmethod
    def from_env(cls) -> KeyStore:
        return cls(path=os.environ.get(KEYS_FILE_ENV) or None)

    @classmethod
    def from_tokens(cls, tokens: Mapping[str, str]) -> KeyStore:
        """Create an in-memory store for dependency injection; do not retain raw keys."""
        return cls([KeyRecord(digest_key(token), team) for token, team in tokens.items()])

    def authenticate(self, headers: Sequence[tuple[bytes, bytes]]) -> Principal | None:
        authorization = [value for name, value in headers if name.lower() == b"authorization"]
        if len(authorization) != 1 or len(authorization[0]) > _MAX_TOKEN_BYTES + 32:
            return None
        match = _BEARER.fullmatch(authorization[0])
        if match is None or len(match.group(1)) > _MAX_TOKEN_BYTES:
            return None
        supplied = digest_key(match.group(1))
        try:
            records = read_key_records(self._path) if self._path is not None else self._records
        except (OSError, ValueError, RecursionError):
            return None
        principal = None
        for record in records:
            if hmac.compare_digest(supplied, record.sha256) and not record.revoked:
                principal = Principal(record.team)
        return principal
