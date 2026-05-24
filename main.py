"""CLI: interactive loop for router + ReAct agent with Bitext tools."""

from __future__ import annotations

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


def main() -> None:
    _configure_logging()

    with Status("[banner]Loading dataset…[/banner]", console=console, spinner="dots"):
        get_sqlite_conn()
        app = build_app()

    console.print(Rule("[banner]Bitext Analyst[/banner]"))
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
            out = app.invoke({"messages": [HumanMessage(content=line)]})

        # Only surface the final AI text — skip human echoes and raw tool JSON.
        for m in out["messages"]:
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
        console.print()


if __name__ == "__main__":
    main()
