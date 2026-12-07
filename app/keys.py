"""Provision or revoke local keys without printing credentials.

Usage:
    python -m app.keys --config keys.json issue --team support --output support.key
    python -m app.keys --config keys.json revoke --key-file support.key
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import secrets
import stat
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

from .auth import KEYS_FILE_ENV, KeyRecord, digest_key, read_key_records

_TOKEN = re.compile(r"[A-Za-z0-9._~+/-]+=*", re.ASCII)


def validate_client_key(token: str) -> str:
    if not 1 <= len(token) <= 512 or not _TOKEN.fullmatch(token):
        raise ValueError("Invalid client key")
    return token


def read_client_key(path: str | Path) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            raise ValueError("Client key must be a private regular file")
        data = stream.read(515)
    if len(data) > 514:
        raise ValueError("Invalid client key")
    return validate_client_key(data.decode("ascii").removesuffix("\n").removesuffix("\r"))


@contextmanager
def _lock_config(path: Path) -> Iterator[None]:
    lock = path.with_name(path.name + ".lock")
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode) or path.is_symlink():
            raise ValueError("Invalid key configuration file")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _write_config(path: Path, records: tuple[KeyRecord, ...]) -> None:
    fd, temp = tempfile.mkstemp(prefix=".keys-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"keys": [asdict(record) for record in records]}, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Validate before replacing the live file, including the reader's size limit.
        read_key_records(Path(temp))
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def issue_key(config: Path, team: str, output: Path) -> None:
    token = secrets.token_urlsafe(32)
    record = KeyRecord(digest_key(token), team)
    with _lock_config(config):
        try:
            records = read_key_records(config)
        except FileNotFoundError:
            records = ()
        if config.resolve() == output.resolve():
            raise ValueError("Key and configuration paths must differ")
        fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="ascii") as stream:
                stream.write(token + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            _write_config(config, (*records, record))
        except BaseException:
            output.unlink(missing_ok=True)
            raise


def revoke_key(config: Path, key_file: Path) -> None:
    digest = digest_key(read_client_key(key_file))
    with _lock_config(config):
        records = read_key_records(config)
        if not any(record.sha256 == digest for record in records):
            raise ValueError("Unknown client key")
        updated = tuple(
            replace(record, revoked=True) if record.sha256 == digest else record for record in records
        )
        if updated != records:
            _write_config(config, updated)


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision or revoke a local server key")
    parser.add_argument("--config", type=Path, default=os.environ.get(KEYS_FILE_ENV))
    actions = parser.add_subparsers(dest="action", required=True)
    issue = actions.add_parser("issue")
    issue.add_argument("--team", required=True)
    issue.add_argument("--output", type=Path, required=True)
    revoke = actions.add_parser("revoke")
    revoke.add_argument("--key-file", type=Path, required=True)
    options = parser.parse_args()
    if options.config is None:
        parser.error(f"--config or {KEYS_FILE_ENV} is required")
    try:
        if options.action == "issue":
            issue_key(options.config, options.team, options.output)
        else:
            revoke_key(options.config, options.key_file)
    except (OSError, ValueError, RecursionError):
        print("Key operation failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
