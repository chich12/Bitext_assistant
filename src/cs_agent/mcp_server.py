"""FastMCP server exposing safe Bitext dataset analysis tools."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import Any

from mcp.server.fastmcp import FastMCP

from cs_agent.bitext_data import get_sqlite_conn

MAX_EXAMPLES = 10

mcp = FastMCP("Bitext Customer Support Dataset")


def _fetch_all(sql: str, params: Sequence[object] = ()) -> list[dict[str, Any]]:
    conn: sqlite3.Connection = get_sqlite_conn()
    cursor = conn.execute(sql, tuple(params))
    columns = [desc[0] for desc in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def _where_clause(
    category: str | None = None, intent: str | None = None
) -> tuple[str, list[str]]:
    clauses: list[str] = []
    params: list[str] = []

    if category is not None:
        clauses.append("category = ?")
        params.append(category)
    if intent is not None:
        clauses.append("intent = ?")
        params.append(intent)

    if not clauses:
        return "", params
    return f" WHERE {' AND '.join(clauses)}", params


def count_rows(category: str | None = None, intent: str | None = None) -> dict[str, Any]:
    """Count Bitext rows, optionally filtered by category and/or intent."""

    where_sql, params = _where_clause(category=category, intent=intent)
    rows = _fetch_all(f"SELECT COUNT(*) AS n FROM bitext{where_sql}", params)
    return {"category": category, "intent": intent, "count": rows[0]["n"]}


def list_categories() -> list[str]:
    """List available Bitext category labels."""

    rows = _fetch_all("SELECT DISTINCT category FROM bitext ORDER BY category")
    return [row["category"] for row in rows]


def list_intents(category: str | None = None) -> list[str]:
    """List available Bitext intent labels, optionally scoped to one category."""

    where_sql, params = _where_clause(category=category)
    rows = _fetch_all(
        f"SELECT DISTINCT intent FROM bitext{where_sql} ORDER BY intent",
        params,
    )
    return [row["intent"] for row in rows]


def show_examples(
    n: int = 5, category: str | None = None, intent: str | None = None
) -> list[dict[str, str]]:
    """Show up to 10 labelled customer-service examples from Bitext."""

    limit = max(1, min(n, MAX_EXAMPLES))
    where_sql, params = _where_clause(category=category, intent=intent)
    rows = _fetch_all(
        (
            "SELECT instruction, response, category, intent "
            f"FROM bitext{where_sql} ORDER BY rowid LIMIT ?"
        ),
        [*params, limit],
    )
    return [
        {
            "instruction": row["instruction"],
            "response": row["response"],
            "category": row["category"],
            "intent": row["intent"],
        }
        for row in rows
    ]


MCP_TOOLS = (count_rows, list_categories, list_intents, show_examples)
MCP_TOOL_NAMES = tuple(tool.__name__ for tool in MCP_TOOLS)

for tool_fn in MCP_TOOLS:
    mcp.tool()(tool_fn)


if __name__ == "__main__":
    mcp.run()
