"""Deterministic tests for the FastMCP Bitext dataset server."""

from __future__ import annotations

from pathlib import Path

from cs_agent import mcp_server


def test_mcp_server_exposes_only_safe_dataset_tools() -> None:
    assert "query_dataset" not in mcp_server.MCP_TOOL_NAMES
    assert set(mcp_server.MCP_TOOL_NAMES) == {
        "count_rows",
        "list_categories",
        "list_intents",
        "show_examples",
    }


def test_count_rows_supports_optional_filters(bitext_db) -> None:
    del bitext_db
    assert mcp_server.count_rows(category="REFUND") == {
        "category": "REFUND",
        "intent": None,
        "count": 2992,
    }
    assert mcp_server.count_rows(category="ACCOUNT", intent="switch_account") == {
        "category": "ACCOUNT",
        "intent": "switch_account",
        "count": 1000,
    }


def test_list_categories_returns_known_labels(bitext_db) -> None:
    del bitext_db
    assert mcp_server.list_categories() == [
        "ACCOUNT",
        "CANCEL",
        "CONTACT",
        "DELIVERY",
        "FEEDBACK",
        "INVOICE",
        "ORDER",
        "PAYMENT",
        "REFUND",
        "SHIPPING",
        "SUBSCRIPTION",
    ]


def test_list_intents_can_be_filtered_by_category(bitext_db) -> None:
    del bitext_db
    assert mcp_server.list_intents(category="REFUND") == [
        "check_refund_policy",
        "get_refund",
        "track_refund",
    ]


def test_show_examples_bounds_limit_and_returns_records(bitext_db) -> None:
    del bitext_db
    examples = mcp_server.show_examples(n=50, category="SHIPPING")
    assert len(examples) == 10
    assert all(example["category"] == "SHIPPING" for example in examples)
    assert all(example["instruction"].strip() for example in examples)
    assert all(example["response"].strip() for example in examples)


def test_readme_includes_mcp_client_test_example() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "MCP client smoke test" in readme
    assert "tests/test_mcp_client.py" in readme
    assert "python -m pytest tests/test_mcp_client.py -q" in readme
    assert 'session.call_tool("count_rows", {"category": "REFUND"})' in readme
