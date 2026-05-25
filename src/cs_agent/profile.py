"""User profile: structured fact extraction persisted via AgentState and a markdown file."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from cs_agent.message_utils import last_turn_messages, message_text

_LOGGER = logging.getLogger(__name__)

PROFILE_EXTRACT_SYSTEM = """You maintain a structured profile for a user based on their conversation with an AI assistant.

You are given:
- EXISTING FACTS: the current profile as a bullet list (may be empty)
- LATEST EXCHANGE: the most recent human turn and assistant reply

Return the COMPLETE updated facts list. Rules:
- Each fact is a short, specific statement (e.g. "Name: Alex", "Interested in: refund intents", "Prefers: tabular output").
- ADD new facts learned from this exchange.
- KEEP existing facts that are still valid.
- REMOVE or UPDATE facts contradicted by new information.
- Do NOT duplicate or rephrase existing facts without adding new information.
- If nothing new was learned about the user, return the existing list unchanged.
- Maximum 20 facts. Prefer precision over volume."""


class ProfileUpdate(BaseModel):
    """Structured output schema for the profile extractor LLM call."""

    facts: list[str] = Field(
        default_factory=list,
        description=(
            "Complete updated list of facts about the user. "
            "Each entry is a short, specific statement."
        ),
    )


def extract_profile_facts(
    llm: ChatOpenAI,
    existing_facts: list[str],
    messages: Sequence[BaseMessage],
) -> list[str]:
    """Return an updated facts list by running the profile extractor over the latest exchange.

    If extraction fails for any reason, the existing facts are returned unchanged.
    """
    last_turn = last_turn_messages(messages)
    if not last_turn:
        return existing_facts

    existing_str = (
        "\n".join(f"- {f}" for f in existing_facts) if existing_facts else "(none yet)"
    )
    context_lines = [
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {text}"
        for m in last_turn
        if isinstance(m, (HumanMessage, AIMessage)) and (text := message_text(m))
    ]
    context_str = "\n".join(context_lines)

    prompt = f"EXISTING FACTS:\n{existing_str}\n\nLATEST EXCHANGE:\n{context_str}"

    extractor = llm.with_structured_output(ProfileUpdate)
    try:
        result: ProfileUpdate = extractor.invoke(
            [SystemMessage(content=PROFILE_EXTRACT_SYSTEM), HumanMessage(content=prompt)]
        )
        _LOGGER.info("profile updated: %d fact(s)", len(result.facts))
        return result.facts
    except Exception as exc:  # noqa: BLE001
        _LOGGER.warning("profile extraction failed, keeping existing facts: %s", exc)
        return existing_facts


def format_profile_for_prompt(facts: list[str]) -> str:
    """Render the facts list as a system-prompt section."""
    if not facts:
        return ""
    bullet_list = "\n".join(f"- {f}" for f in facts)
    return f"\n\n## What I know about you\n{bullet_list}"


def load_facts_from_file(path: Path) -> list[str]:
    """Read facts from a markdown bullet-list file.

    Each line starting with '- ' is treated as one fact.
    Returns an empty list if the file does not exist.
    """
    if not path.exists():
        return []
    facts: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            fact = stripped[2:].strip()
            if fact:
                facts.append(fact)
    _LOGGER.debug("loaded %d fact(s) from %s", len(facts), path)
    return facts


def save_facts_to_file(facts: list[str], path: Path) -> None:
    """Write facts to a markdown file as a human-readable bullet list.

    The file is created (including parent directories) if it does not exist.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# User Profile\n\n"]
    if facts:
        lines.extend(f"- {f}\n" for f in facts)
    else:
        lines.append("_(no facts recorded yet)_\n")
    path.write_text("".join(lines), encoding="utf-8")
    _LOGGER.debug("saved %d fact(s) to %s", len(facts), path)
