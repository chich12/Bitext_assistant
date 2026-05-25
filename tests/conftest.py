"""Pytest fixtures for Bitext analyst agent tests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from cs_agent import config as app_config
from cs_agent.bitext_data import get_sqlite_conn, load_bitext_train
from reporting import QueryReportWriter, case_id_from_item

REPORT_ROOT = Path(__file__).resolve().parent.parent / "test_reports"


@pytest.fixture(scope="session")
def llm_env_ready() -> bool:
    try:
        app_config.require_llm_env()
    except RuntimeError:
        return False
    return True


@pytest.fixture(scope="session")
def bitext_db():
    """Load HF dataset and SQLite cache once per test session."""
    load_bitext_train()
    return get_sqlite_conn()


@pytest.fixture(scope="session")
def app(llm_env_ready: bool):
    if not llm_env_ready:
        pytest.skip("OPENAI_API_KEY, OPENAI_BASE_URL, and OPENAI_MODEL must be set")
    from cs_agent.agent import build_app

    load_bitext_train()
    return build_app()


@pytest.fixture(scope="session")
def query_report_writer(request: pytest.FixtureRequest) -> QueryReportWriter:
    """Persist one JSON + Markdown report per integration-test session."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    writer = QueryReportWriter(REPORT_ROOT / stamp)
    request.session.query_report_writer = writer
    yield writer
    writer.finalize()
    print(f"\nQuery test report written to: {writer.path / 'summary.md'}")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Attach pass/fail outcome to the saved case report."""
    outcome = yield
    report = outcome.get_result()
    if report.when != "call":
        return

    case_id = case_id_from_item(item)
    if case_id is None:
        return

    writer: QueryReportWriter | None = getattr(item.session, "query_report_writer", None)
    if writer is None:
        return

    if report.passed:
        writer.set_outcome(case_id, "passed")
    elif report.failed:
        writer.set_outcome(case_id, "failed", failure=str(report.longrepr))
    elif report.skipped:
        writer.set_outcome(case_id, "skipped", failure=str(report.longrepr))
