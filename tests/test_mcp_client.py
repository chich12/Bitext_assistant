"""Smoke test the FastMCP server through a real stdio MCP client."""

from __future__ import annotations

import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def test_mcp_client_can_call_count_rows_tool() -> None:
    async def call_tool() -> dict:
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "cs_agent.mcp_server"],
        )

        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                assert {tool.name for tool in tools.tools} == {
                    "count_rows",
                    "list_categories",
                    "list_intents",
                    "show_examples",
                }

                result = await session.call_tool(
                    "count_rows", {"category": "REFUND"}
                )
                return json.loads(result.content[0].text)

    assert asyncio.run(call_tool()) == {
        "category": "REFUND",
        "intent": None,
        "count": 2992,
    }
