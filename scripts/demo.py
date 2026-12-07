"""Use the demo API or the same stdio bridge configured for Claude Desktop."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.keys import read_client_key


async def mcp_command(base_url: str, key_file: Path, action: str) -> dict:
    config = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.claude_bridge", "--url", base_url + "/mcp",
              "--key-file", str(key_file.resolve())],
    )
    async with stdio_client(config) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            if action == "tools":
                return {"tools": sorted(item.name for item in (await session.list_tools()).tools)}
            result = await session.call_tool("list_sources")
            if result.isError or result.structuredContent is None:
                raise RuntimeError("MCP request failed")
            return result.structuredContent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, default=Path("var/general.key"))
    parser.add_argument("--url", default=os.environ.get("SKA_DEMO_URL", "http://127.0.0.1:8000"))
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask")
    ask.add_argument("question")
    commands.add_parser("tools")
    commands.add_parser("sources")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    if args.command == "ask":
        token = read_client_key(args.key)
        with httpx.Client(timeout=130, trust_env=False) as client:
            response = client.post(base + "/ask", json={"question": args.question},
                                   headers={"Authorization": f"Bearer {token}"})
        response.raise_for_status()
        answer = response.json()
    else:
        answer = asyncio.run(mcp_command(base, args.key, args.command))
    print(json.dumps(answer, indent=2))


if __name__ == "__main__":
    main()
