"""Deterministic checks on the Bitext SQLite layer (no LLM)."""

from __future__ import annotations

import json

from cs_agent.agent import REACT_SYSTEM
from cs_agent.tools import QueryDatasetArgs, query_dataset


def _rows(payload: str) -> list[dict]:
    data = json.loads(payload)
    assert "error" not in data, data.get("error")
    return data["rows"]


def test_distinct_categories(bitext_db) -> None:
    del bitext_db
    payload = query_dataset.invoke(
        {"sql": "SELECT DISTINCT category FROM bitext ORDER BY category"}
    )
    categories = {row["category"] for row in _rows(payload)}
    assert categories == {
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
    }


def test_refund_category_count(bitext_db) -> None:
    del bitext_db
    payload = query_dataset.invoke(
        {"sql": "SELECT COUNT(*) AS n FROM bitext WHERE category = 'REFUND'"}
    )
    count = _rows(payload)[0]["n"]
    assert count == 2992


def test_shipping_sample(bitext_db) -> None:
    del bitext_db
    payload = query_dataset.invoke(
        {
            "sql": (
                "SELECT instruction FROM bitext WHERE category = 'SHIPPING' "
                "LIMIT 5"
            )
        }
    )
    rows = _rows(payload)
    assert len(rows) == 5
    assert all(row["instruction"].strip() for row in rows)


def test_account_intent_distribution(bitext_db) -> None:
    del bitext_db
    payload = query_dataset.invoke(
        {
            "sql": (
                "SELECT intent, COUNT(*) AS n FROM bitext "
                "WHERE category = 'ACCOUNT' GROUP BY intent ORDER BY n DESC LIMIT 3"
            )
        }
    )
    rows = _rows(payload)
    assert rows[0]["intent"] == "switch_account"
    assert rows[0]["n"] == 1000


def test_complaint_intent_exists(bitext_db) -> None:
    del bitext_db
    payload = query_dataset.invoke(
        {
            "sql": (
                "SELECT COUNT(*) AS n FROM bitext "
                "WHERE intent LIKE '%complaint%'"
            )
        }
    )
    assert _rows(payload)[0]["n"] == 1000


def test_prompt_documents_actual_category_intent_pairs() -> None:
    assert (
        "ACCOUNT: create_account, delete_account, edit_account, "
        "recover_password, registration_problems, switch_account"
    ) in REACT_SYSTEM
    assert "SHIPPING: change_shipping_address, set_up_shipping_address" in REACT_SYSTEM
    assert "SHIPPING does not have a complaint intent" in REACT_SYSTEM


def test_query_tool_description_lists_label_pairs() -> None:
    description = QueryDatasetArgs.model_fields["sql"].description
    assert description is not None
    assert "Available category/intent pairs" in description
    assert "FEEDBACK: complaint, review" in description
    assert "SHIPPING: change_shipping_address, set_up_shipping_address" in description
    assert "Do not combine category and intent values unless that pair is listed" in description


def test_rejects_non_select() -> None:
    payload = query_dataset.invoke({"sql": "DELETE FROM bitext"})
    data = json.loads(payload)
    assert "error" in data
