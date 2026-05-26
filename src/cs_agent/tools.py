"""LangChain tools over the Bitext customer-service dataset (SQLite-backed)."""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from cs_agent.bitext_data import get_sqlite_conn

# Hard cap on rows returned to the agent to keep context windows manageable.
_MAX_ROWS = 200

# Only SELECT statements are permitted.
_SELECT_RE = re.compile(r"^\s*SELECT\b", re.IGNORECASE)


class QueryDatasetArgs(BaseModel):
    sql: str = Field(
        ...,
        description=(
            "A read-only SELECT against the `bitext` SQLite table.\n"
            "Dataset contents: 26,872 labelled customer-service examples.\n"
            "Columns: instruction, response, category, intent, flags.\n"
            "  instruction — customer's raw utterance\n"
            "  response    — ideal support-agent reply\n"
            "  category    — UPPER_CASE topic group (e.g. REFUND, ORDER)\n"
            "  intent      — lower_snake_case label (e.g. track_refund, cancel_order)\n"
            "  flags       — language-generation tags (e.g. B, I, Q, W)\n"
            "Available category/intent pairs:\n"
            "  ACCOUNT: create_account, delete_account, edit_account, recover_password, registration_problems, switch_account\n"
            "  CANCEL: check_cancellation_fee\n"
            "  CONTACT: contact_customer_service, contact_human_agent\n"
            "  DELIVERY: delivery_options, delivery_period\n"
            "  FEEDBACK: complaint, review\n"
            "  INVOICE: check_invoice, get_invoice\n"
            "  ORDER: cancel_order, change_order, place_order, track_order\n"
            "  PAYMENT: check_payment_methods, payment_issue\n"
            "  REFUND: check_refund_policy, get_refund, track_refund\n"
            "  SHIPPING: change_shipping_address, set_up_shipping_address\n"
            "  SUBSCRIPTION: newsletter_subscription\n"
            "Rules:\n"
            "  - Always include LIMIT (hard cap 200). Row fetches: LIMIT 5. Aggregations: LIMIT 50.\n"
            "  - Only SELECT columns you will actually show the user.\n"
            "  - category values are UPPER_CASE; intent values are lower_snake_case.\n"
            "  - Do not combine category and intent values unless that pair is listed above.\n"
            "  - For mismatched wording like 'shipping complaints', inspect category intents first; complaint belongs to FEEDBACK, not SHIPPING.\n"
            "  - Substring search: instruction LIKE '%keyword%'\n"
            "Common patterns:\n"
            "  Total rows   : SELECT COUNT(*) AS total FROM bitext\n"
            "  By category  : SELECT category, COUNT(*) AS n FROM bitext GROUP BY category ORDER BY n DESC\n"
            "  By intent    : SELECT intent, COUNT(*) AS n FROM bitext GROUP BY intent ORDER BY n DESC LIMIT 27\n"
            "  Scoped distrib: SELECT intent, COUNT(*) AS n FROM bitext WHERE category='REFUND' GROUP BY intent ORDER BY n DESC\n"
            "  Percentage   : SELECT intent, ROUND(COUNT(*)*100.0/(SELECT COUNT(*) FROM bitext),2) AS pct FROM bitext GROUP BY intent ORDER BY pct DESC LIMIT 27\n"
            "  Filter+count : SELECT COUNT(*) AS n FROM bitext WHERE category='ORDER' AND instruction LIKE '%cancel%'\n"
            "  Flags distrib: SELECT flags, COUNT(*) AS n FROM bitext GROUP BY flags ORDER BY n DESC LIMIT 20\n"
            "  Random sample: SELECT instruction FROM bitext WHERE intent='complaint' ORDER BY RANDOM() LIMIT 5"
        ),
    )


@tool("query_dataset", args_schema=QueryDatasetArgs)
def query_dataset(sql: str) -> str:
    """Run a read-only SELECT query against the Bitext SQLite table.

    Use for any question requiring real data: row examples, counts, distributions,
    GROUP BY aggregations, substring search, or random sampling.

    Returns JSON with 'columns', 'rows', and 'row_count', or an 'error' key on failure.
    Only SELECT statements are accepted — writes are blocked at the DB level.
    """
    if not _SELECT_RE.match(sql):
        return json.dumps({"error": "Only SELECT statements are allowed."}, ensure_ascii=False)

    conn: sqlite3.Connection = get_sqlite_conn()
    try:
        cursor = conn.execute(sql)
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchmany(_MAX_ROWS)
        return json.dumps(
            {
                "columns": columns,
                "rows": [dict(zip(columns, row)) for row in rows],
                "row_count": len(rows),
            },
            ensure_ascii=False,
            indent=2,
        )
    except sqlite3.Error as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)


TOOLS: list[Any] = [query_dataset]
