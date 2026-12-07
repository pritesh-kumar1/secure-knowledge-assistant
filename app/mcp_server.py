"""Stateless Streamable HTTP MCP for the three scoped retrieval operations."""

from __future__ import annotations

import json
from typing import Annotated

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send


def _utf8(value: str) -> str:
    value.encode("utf-8")
    return value


Query = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000), AfterValidator(_utf8)
]
Identifier = Annotated[str, StringConstraints(min_length=1, max_length=160, pattern=r"^\S+$")]
Limit = Annotated[int, Field(ge=1, le=20)]
REQUEST_CONTEXT = "ska_request_context"


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchInput(_Input):
    query: Query
    limit: Limit = 5


class SectionInput(_Input):
    doc_id: Identifier
    section_id: Identifier


class ListInput(_Input):
    pass


class Source(BaseModel):
    model_config = ConfigDict(strict=True)

    doc_id: str
    title: str
    version: str
    date: str


class Citation(Source):
    chapter: str | None
    section: str
    section_id: str


class Section(Citation):
    text: str


class SearchHit(Section):
    score: Annotated[float, Field(allow_inf_nan=False)]


_TOOLS = {
    "search_knowledge": (SearchInput, "Search knowledge available to the authenticated team."),
    "get_document_section": (SectionInput, "Read an accessible document section by its identifiers."),
    "list_sources": (ListInput, "List knowledge sources available to the authenticated team."),
}
TOOL_NAMES = frozenset(_TOOLS)


def _error(message: str) -> types.ServerResult:
    return types.ServerResult(
        types.CallToolResult(content=[types.TextContent(type="text", text=message)], isError=True)
    )


def _retrieve(repository, name: str, team: str, args: _Input) -> dict:
    if name == "search_knowledge":
        rows = repository.search(team, args.query, args.limit)
        return {"results": [SearchHit.model_validate(row).model_dump() for row in rows]}
    if name == "get_document_section":
        row = repository.get_section(team, args.doc_id, args.section_id)
        return {"section": None if row is None else Section.model_validate(row).model_dump()}
    return {
        "sources": [Source.model_validate(row).model_dump() for row in repository.list_sources(team)]
    }


class MCPTransport:
    def __init__(self, repository) -> None:
        server = Server("secure-knowledge-assistant")

        @server.list_tools()
        async def list_tools() -> list[types.Tool]:
            return [
                types.Tool(name=name, description=description, inputSchema=model.model_json_schema())
                for name, (model, description) in _TOOLS.items()
            ]

        async def call_tool(request: types.CallToolRequest) -> types.ServerResult:
            # The SDK carries the actual Starlette request on stateless HTTP messages.
            # Never infer the principal from arguments or persist it in MCP sessions.
            http_request = server.request_context.request
            context = None if http_request is None else getattr(http_request.state, REQUEST_CONTEXT, None)
            if context is None:
                return _error("Unauthorized")
            principal, audit = context
            name, arguments = request.params.name, request.params.arguments
            definition = _TOOLS.get(name)
            if definition is None:
                audit.outcome = "invalid"
                return _error("Invalid tool request")
            audit.operation = name
            try:
                args = definition[0].model_validate({} if arguments is None else arguments)
            except ValidationError:
                audit.outcome = "invalid"
                return _error("Invalid tool request")
            if isinstance(args, SearchInput):
                audit.query = args.query
            elif isinstance(args, SectionInput):
                audit.query = f"{args.doc_id}\0{args.section_id}"
            try:
                result = await run_in_threadpool(
                    lambda: _retrieve(repository(), name, principal.team, args)
                )
                not_found = (
                    (name == "search_knowledge" and not result["results"])
                    or (name == "get_document_section" and result["section"] is None)
                )
                text = "Not found" if not_found else json.dumps(
                    result, ensure_ascii=False, allow_nan=False
                )
                text.encode("utf-8")
                response = types.ServerResult(
                    types.CallToolResult(
                        content=[types.TextContent(type="text", text=text)],
                        structuredContent=result,
                    )
                )
            except Exception:
                audit.outcome = "unavailable"
                return _error("Service unavailable")
            audit.outcome = "not_found" if not_found else "ok"
            return response

        # A low-level handler keeps SDK validation messages (which can include
        # request arguments) out of JSON-RPC results and service logs.
        server.request_handlers[types.CallToolRequest] = call_tool

        self.manager = StreamableHTTPSessionManager(
            app=server,
            event_store=None,
            json_response=True,
            stateless=True,
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self.manager.handle_request(scope, receive, send)
