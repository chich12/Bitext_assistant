"""CLI: interactive loop for router + ReAct agent with Bitext tools."""

from __future__ import annotations

import argparse
import logging
import os

from langchain_core.messages import HumanMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.status import Status
from rich.theme import Theme

from cs_agent.agent import build_app
from cs_agent.bitext_data import get_sqlite_conn

_THEME = Theme(
    {
        "banner": "bold cyan",
        "you": "bold green",
        "assistant": "bold blue",
        "hint": "dim",
    }
)

console = Console(theme=_THEME, highlight=False)


def _configure_logging() -> None:
    level_name = os.environ.get("LOG_LEVEL", "WARNING").upper()
    logging.basicConfig(
        level=getattr(logging, level_name, logging.WARNING),
        format="%(levelname)s %(name)s %(message)s",
    )
    # Keep internal loggers quiet unless the user explicitly raises the level.
    for noisy in ("httpx", "httpcore", "openai", "langchain", "datasets", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(
            max(getattr(logging, level_name, logging.WARNING), logging.WARNING)
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bitext Analyst – interactive LangGraph ReAct agent"
    )
    parser.add_argument(
        "--session",
        default="default",
        metavar="SESSION_ID",
        help=(
            "Conversation session ID.  Reusing the same ID across restarts "
            "restores the full conversation history from the checkpoint DB "
            "(default: 'default')."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    session_id: str = args.session
    invoke_config = {"configurable": {"thread_id": session_id}}

    _configure_logging()

    with Status("[banner]Loading dataset…[/banner]", console=console, spinner="dots"):
        get_sqlite_conn()
        app = build_app()

    console.print(Rule("[banner]Bitext Analyst[/banner]"))
    console.print(f"[hint]Session: [bold]{session_id}[/bold]  — restart with the same --session ID to continue this conversation.[/hint]")
    console.print("[hint]Ask anything about the Bitext customer-service dataset. Type 'quit' to exit.[/hint]\n")

    while True:
        try:
            line = console.input("[you]you>[/you] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not line:
            continue
        if line.lower() in {"quit", "exit"}:
            break

        with Status("[assistant]Thinking…[/assistant]", console=console, spinner="dots"):
            # Snapshot how many messages exist before this turn so we can
            # display only the newly appended messages (avoids reprinting the
            # full history when restoring a long session).
            prior_state = app.get_state(invoke_config)
            prior_count = len(prior_state.values.get("messages", [])) if prior_state.values else 0

            out = app.invoke(
                {"messages": [HumanMessage(content=line)]},
                config=invoke_config,
            )

        new_messages = out["messages"][prior_count:]

        # Only surface the final AI text — skip human echoes and raw tool JSON.
        for m in new_messages:
            if m.type != "ai":
                continue
            text = m.content if isinstance(m.content, str) else str(m.content)
            if not text.strip():
                continue
            console.print(
                Panel(
                    Markdown(text.strip()),
                    title="[assistant]Assistant[/assistant]",
                    border_style="blue",
                    padding=(1, 2),
                )
            )

        # Reasoning trail: tool calls and observations for the turn.
        for m in new_messages:
            m.pretty_print()

        console.print()

if __name__ == "__main__":
    main()
