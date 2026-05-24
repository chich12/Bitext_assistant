"""Load settings from the environment (.env supported via python-dotenv)."""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL: str | None = os.getenv("OPENAI_BASE_URL")
OPENAI_MODEL: str | None = os.getenv("OPENAI_MODEL")

MAX_AGENT_ITERATIONS: int = 12


def require_llm_env() -> None:
    """Fail fast with a clear message if Nebius / OpenAI-compatible env is incomplete."""
    missing = [name for name, val in (
        ("OPENAI_API_KEY", OPENAI_API_KEY),
        ("OPENAI_BASE_URL", OPENAI_BASE_URL),
        ("OPENAI_MODEL", OPENAI_MODEL),
    ) if not val or not str(val).strip()]
    if missing:
        raise RuntimeError(
            "Missing LLM environment variables: "
            + ", ".join(missing)
            + ". Copy .env.example to .env and fill in Nebius Token Factory values."
        )
