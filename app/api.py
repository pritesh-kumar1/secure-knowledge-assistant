"""ASGI application for the authenticated REST and MCP interfaces."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.security import HTTPBearer
from mcp import types
from mcp.shared.version import SUPPORTED_PROTOCOL_VERSIONS
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .audit import AuditCall, AuditLog
from .auth import KeyStore
from .mcp_server import MCPTransport, REQUEST_CONTEXT, TOOL_NAMES, Citation, Query

_MAX_REQUEST_BYTES = 64 * 1024
_MCP_PROTOCOL_METHODS = frozenset({"initialize", "ping", "tools/list", "tools/call"})
_PROTECTED_PATHS = frozenset({"/ask", "/mcp"})


class AnswerInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    question: Query


class AnswerOutput(BaseModel):
    model_config = ConfigDict(strict=True)

    answer: str
    citations: list[Citation]


class APIError(BaseModel):
    detail: str


class _Runtime:
    def __init__(self, repository, graph) -> None:
        self._repository = repository
        self._graph = graph
        self._lock = Lock()

    def _ensure(self) -> None:
        with self._lock:
            if self._repository is None or self._graph is None:
                from .runtime import build_runtime

                repository, graph = build_runtime()
                if self._repository is None:
                    self._repository = repository
                if self._graph is None:
                    self._graph = graph

    def repository(self):
        if self._repository is None:
            self._ensure()
        return self._repository

    def graph(self):
        if self._graph is None:
            self._ensure()
        return self._graph


def _rest_error(status: int, detail: str, *, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=status, headers=headers)


def _mcp_error(identifier, code: int, detail: str, *, status: int = 200) -> JSONResponse:
    return JSONResponse(
        {"jsonrpc": "2.0", "id": identifier, "error": {"code": code, "message": detail}},
        status_code=status,
    )


def _origin_allowed(scope: Scope) -> bool:
    headers = scope["headers"]
    origins = [value for name, value in headers if name.lower() == b"origin"]
    if not origins:
        return True
    hosts = [value for name, value in headers if name.lower() == b"host"]
    scheme = scope.get("scheme", "http").encode("ascii")
    return len(origins) == len(hosts) == 1 and origins[0] == scheme + b"://" + hosts[0]


def _inspect_mcp(body: bytes, call: AuditCall) -> Response | None:
    try:
        parsed = json.loads(body)
    except (ValueError, RecursionError):
        call.operation = "mcp.request"
        return _mcp_error(None, -32700, "Invalid request", status=400)
    if isinstance(parsed, dict) and parsed.get("method") == "tools/call":
        params = parsed.get("params")
        name = params.get("name") if isinstance(params, dict) else None
        call.operation = name if isinstance(name, str) and name in TOOL_NAMES else "mcp.tool_call"
    try:
        message = types.JSONRPCMessage.model_validate(parsed).root
    except ValidationError:
        call.operation = call.operation or "mcp.request"
        return _mcp_error(None, -32600, "Invalid request", status=400)
    if isinstance(message, types.JSONRPCRequest):
        if message.method not in _MCP_PROTOCOL_METHODS:
            return _mcp_error(message.id, -32601, "Method not found")
        try:
            types.ClientRequest.model_validate(parsed)
        except ValidationError:
            return _mcp_error(message.id, -32602, "Invalid request")
    elif isinstance(message, types.JSONRPCNotification):
        if call.operation:
            return _mcp_error(None, -32600, "Invalid request", status=400)
        try:
            types.ClientNotification.model_validate(parsed)
        except ValidationError:
            return Response(status_code=202)
    else:
        # This server does not issue requests requiring client responses.
        return Response(status_code=202)
    return None


async def _read_limited(receive: Receive) -> bytes | None:
    body = bytearray()
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise ClientDisconnect()
        part = message.get("body", b"")
        if len(part) > _MAX_REQUEST_BYTES - len(body):
            return None
        body.extend(part)
        if not message.get("more_body", False):
            return bytes(body)


class _RequestSecurity:
    def __init__(self, app: ASGIApp, *, keys: KeyStore, audit: AuditLog) -> None:
        self.app, self.keys, self.audit = app, keys, audit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        root = scope.get("root_path", "").rstrip("/")
        if root and path.startswith(root + "/"):
            path = path[len(root):]
        if path not in _PROTECTED_PATHS:
            await self.app(scope, receive, send)
            return
        mcp = path == "/mcp"
        posting = scope["method"] == "POST"
        call = AuditCall(operation=None if mcp else "answer")
        principal = None
        status = 503
        sent = False

        async def send_private(message: Message) -> None:
            nonlocal status, sent
            if message["type"] == "http.response.start":
                status = message["status"]
                sent = True
                headers = [(key, value) for key, value in message["headers"] if key != b"cache-control"]
                message = {**message, "headers": [*headers, (b"cache-control", b"no-store")]}
            await send(message)

        try:
            principal = await run_in_threadpool(self.keys.authenticate, scope["headers"])
            if principal is None:
                call.operation = call.operation or ("mcp.request" if posting else None)
                call.outcome = "unauthorized"
                response = _rest_error(401, "Unauthorized", headers={"WWW-Authenticate": "Bearer"})
                await response(scope, receive, send_private)
                return

            if mcp:
                if not _origin_allowed(scope):
                    call.operation = "mcp.request" if posting else None
                    await _mcp_error(None, -32600, "Invalid request", status=403)(
                        scope, receive, send_private
                    )
                    return
                if not posting:
                    # A stateless JSON transport has no SSE stream or session to delete.
                    await Response(status_code=405, headers={"Allow": "POST"})(scope, receive, send_private)
                    return

            scope = {**scope, "state": {**scope.get("state", {}), REQUEST_CONTEXT: (principal, call)}}
            receive_for_app = receive
            if posting:
                body = await _read_limited(receive)
                if body is None:
                    call.operation = call.operation or "mcp.request"
                    call.outcome = "invalid"
                    response = (
                        _mcp_error(None, -32600, "Invalid request", status=400)
                        if mcp else _rest_error(422, "Invalid request")
                    )
                    await response(scope, receive, send_private)
                    return

                pending = True

                async def replay_once() -> Message:
                    nonlocal pending
                    if pending:
                        pending = False
                        return {"type": "http.request", "body": body, "more_body": False}
                    return await receive()

                receive_for_app = replay_once
                if mcp:
                    response = _inspect_mcp(body, call)
                    if response is not None:
                        call.outcome = "invalid"
                        await response(scope, receive_for_app, send_private)
                        return
                else:
                    try:
                        json.loads(body)
                    except (ValueError, RecursionError):
                        await _rest_error(422, "Invalid request")(scope, receive_for_app, send_private)
                        return

            if mcp:
                versions = [value for name, value in scope["headers"] if name.lower() == b"mcp-protocol-version"]
                if versions and (
                    len(versions) != 1
                    or versions[0].decode("latin-1") not in SUPPORTED_PROTOCOL_VERSIONS
                ):
                    await _mcp_error(None, -32600, "Invalid request", status=400)(
                        scope, receive_for_app, send_private
                    )
                    return
            await self.app(scope, receive_for_app, send_private)
        except ClientDisconnect:
            call.outcome = "unavailable"
        except Exception:
            call.outcome = "unavailable"
            call.operation = call.operation or ("mcp.request" if posting else None)
            if not sent:
                response = (
                    _mcp_error(None, -32603, "Service unavailable", status=503)
                    if mcp else _rest_error(503, "Service unavailable")
                )
                await response(scope, receive, send_private)
        finally:
            if call.operation:
                outcome = call.outcome or (
                    "unavailable" if status >= 500 else "invalid" if status >= 400 else "ok"
                )
                self.audit.record(
                    call.operation, outcome, query=call.query,
                    team=None if principal is None else principal.team,
                )


class _MCPEndpoint:
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await scope["app"].state.mcp_transport(scope, receive, send)


def create_app(repository=None, graph=None, keys=None, audit=None) -> FastAPI:
    runtime = _Runtime(repository, graph)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        transport = MCPTransport(runtime.repository)
        async with transport.manager.run():
            application.state.mcp_transport = transport
            try:
                yield
            finally:
                del application.state.mcp_transport

    application = FastAPI(title="Secure Knowledge Assistant", lifespan=lifespan, redirect_slashes=False)
    application.add_middleware(
        _RequestSecurity,
        keys=KeyStore.from_env() if keys is None else keys,
        audit=AuditLog.from_env() if audit is None else audit,
    )

    @application.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return _rest_error(422, "Invalid request")

    @application.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @application.post(
        "/ask",
        response_model=AnswerOutput,
        dependencies=[Security(HTTPBearer(bearerFormat="API key", auto_error=False))],
        responses={
            401: {"model": APIError, "description": "Missing, invalid, or revoked API key"},
            422: {"model": APIError, "description": "Invalid request"},
            503: {"model": APIError, "description": "Local service unavailable"},
        },
    )
    def answer(payload: AnswerInput, request: Request) -> JSONResponse:
        principal, call = request.scope["state"][REQUEST_CONTEXT]
        call.query = payload.question
        try:
            result = runtime.graph().answer(principal.team, payload.question)
            output = AnswerOutput.model_validate(result)
            if output.answer == "I don't know" and not output.citations:
                call.outcome = "abstained"
            return JSONResponse(output.model_dump())
        except Exception:
            return _rest_error(503, "Service unavailable")

    application.router.routes.append(Route("/mcp", _MCPEndpoint()))
    return application


app = create_app()
