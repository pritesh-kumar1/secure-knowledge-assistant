"""MCP stdio entrypoint for Claude Desktop; forwards requests to Streamable HTTP."""

from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

from .keys import read_client_key

_MAX_REQUEST = 64 * 1024
_MAX_RESPONSE = 16 * 1024 * 1024
_TIMEOUT = 120


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _validate_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    if (
        parts.scheme not in {"https", "http"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or any(ord(char) <= 32 for char in url)
    ):
        raise ValueError("Invalid MCP URL")
    _ = parts.port  # Reject a malformed port before reading the credential.
    if parts.scheme == "http" and parts.hostname != "localhost":
        try:
            local = ipaddress.ip_address(parts.hostname).is_loopback
        except ValueError:
            local = False
        if not local:
            raise ValueError("Remote MCP URLs require HTTPS")
    return url


def _error(identifier, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": identifier, "error": {"code": code, "message": message}}


class Bridge:
    def __init__(self, url: str, key_file: str) -> None:
        self._url = _validate_url(url)
        self._key = read_client_key(key_file)
        self._protocol_version: str | None = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def forward(self, payload: bytes) -> dict | None:
        try:
            message = json.loads(payload)
        except (ValueError, RecursionError):
            return _error(None, -32700, "Invalid request")
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _error(None, -32600, "Invalid request")

        identifier = message.get("id")
        if "id" in message and type(identifier) not in {int, str}:
            return _error(None, -32600, "Invalid request")
        if isinstance(identifier, str) and self._key in identifier:
            return _error(None, -32600, "Invalid request")
        wants_response = "id" in message and isinstance(message.get("method"), str)

        def failure(code: int = -32603, detail: str = "Service unavailable") -> dict | None:
            return _error(identifier, code, detail) if wants_response else None

        headers = {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._protocol_version and message.get("method") != "initialize":
            headers["MCP-Protocol-Version"] = self._protocol_version
        try:
            request = urllib.request.Request(self._url, data=payload, headers=headers, method="POST")
            with self._opener.open(request, timeout=_TIMEOUT) as response:
                if not wants_response:
                    return None
                if response.status != 200 or response.headers.get_content_type() != "application/json":
                    return failure()
                body = response.read(_MAX_RESPONSE + 1)
            if len(body) > _MAX_RESPONSE or self._key.encode("ascii") in body:
                return failure()
            reply = json.loads(body)
            if (
                not isinstance(reply, dict)
                or reply.get("jsonrpc") != "2.0"
                or type(reply.get("id")) is not type(identifier)
                or reply["id"] != identifier
            ):
                return failure()
            if "error" in reply:
                error = reply["error"]
                code = error.get("code") if isinstance(error, dict) else None
                if code == -32601:
                    return failure(-32601, "Method not found")
                if code in (-32700, -32600, -32602):
                    return failure(code, "Invalid request")
                return failure()
            result = reply.get("result")
            if not isinstance(result, dict):
                return failure()
            if message.get("method") == "initialize":
                version = result.get("protocolVersion")
                if not isinstance(version, str) or not (
                    len(version) == 10 and all(c in "0123456789-" for c in version)
                ):
                    return failure()
                self._protocol_version = version
            return {"jsonrpc": "2.0", "id": identifier, "result": result}
        except urllib.error.HTTPError as error:
            try:
                if error.code == 401:
                    return failure(-32001, "Unauthorized")
                if error.code in {400, 413, 415, 422}:
                    return failure(-32600, "Invalid request")
                return failure()
            finally:
                error.close()
        except (OSError, ValueError, RecursionError, http.client.HTTPException):
            return failure()


def main() -> int:
    parser = argparse.ArgumentParser(description="Bridge Claude Desktop stdio to the MCP endpoint")
    parser.add_argument("--url", default=os.environ.get("SKA_MCP_URL"))
    parser.add_argument(
        "--key-file",
        default=os.environ.get("SKA_CLIENT_KEY_FILE") or os.environ.get("SKA_API_KEY_FILE"),
    )
    args = parser.parse_args()
    url = args.url
    if url is None and (base_url := os.environ.get("SKA_SERVER_URL")):
        url = base_url.rstrip("/") + "/mcp"
    if not url or not args.key_file:
        return 1
    try:
        bridge = Bridge(url, args.key_file)
        while line := sys.stdin.buffer.readline(_MAX_REQUEST + 2):
            if len(line.rstrip(b"\r\n")) > _MAX_REQUEST:
                while line and not line.endswith(b"\n"):
                    line = sys.stdin.buffer.readline(_MAX_REQUEST + 2)
                result = _error(None, -32600, "Invalid request")
            elif not line.strip():
                continue
            else:
                result = bridge.forward(line.rstrip(b"\r\n"))
            if result is not None:
                sys.stdout.write(json.dumps(result, ensure_ascii=True, separators=(",", ":")) + "\n")
                sys.stdout.flush()
    except (OSError, ValueError, RecursionError):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
