"""CLI: interactive loop for the router-only LangGraph (no tools / ReAct yet)."""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from cs_agent.graph import build_app


def main() -> None:
    app = build_app()
    print("Router-only graph — type a message (or 'quit').\n")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.lower() in {"quit", "exit"}:
            break
        out = app.invoke({"messages": [HumanMessage(content=line)]})
        for m in out["messages"]:
            role = m.type
            text = m.content if isinstance(m.content, str) else str(m.content)
            if text.strip():
                print(f"{role}: {text.strip()}")
        print()


if __name__ == "__main__":
    main()
