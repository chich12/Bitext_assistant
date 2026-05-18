"""Agent tools: add LangChain `@tool` callables with Pydantic argument schemas here."""

from __future__ import annotations

# Example (uncomment when you add your first tool):
# from langchain_core.tools import tool
# from pydantic import BaseModel, Field
#
# class ExampleArgs(BaseModel):
#     q: str = Field(description="Short natural-language hint for the tool.")
#
# @tool("example_tool", args_schema=ExampleArgs)
# def example_tool(q: str) -> str:
#     """Describe clearly when the model should call this tool."""
#     return f"echo: {q}"

TOOLS: list = []
