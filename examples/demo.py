"""Scripted demo — runs three banking scenarios end-to-end without prompting.

Run with:   uv run python examples/demo.py

Requires an ANTHROPIC_API_KEY or OPENAI_API_KEY in your environment / .env.
"""

from __future__ import annotations

import os
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule

from bank_buddy.graph import build_graph_with_sqlite

console = Console()

SCENARIOS = [
    ("Account inquiry", "What's the balance across all my accounts?"),
    (
        "Fraud sweep (auto-approves the freeze)",
        "Can you check my checking account for any suspicious activity from "
        "last night? If anything looks fraudulent, freeze the card.",
    ),
    (
        "Loan + compliance combo",
        "I want to take out a $20,000 personal loan over 5 years. Am I "
        "eligible, and what would the monthly payment be? Also, what's the "
        "daily limit on international wires?",
    ),
]


def _print_assistant(events, seen: set[str]) -> None:
    for ev in events:
        # In some LangGraph versions, interrupt events arrive as tuples
        # like (("__interrupt__",), payload) instead of {node: update}.
        # Normalize to a dict-of-updates we can iterate.
        if isinstance(ev, dict):
            items = ev.items()
        elif isinstance(ev, tuple) and len(ev) == 2:
            items = [(str(ev[0]), ev[1])]
        else:
            continue
        for _node, update in items:
            if not isinstance(update, dict):
                continue
            for msg in update.get("messages", []) or []:
                if not isinstance(msg, AIMessage) or msg.tool_calls or not msg.content:
                    continue
                msg_id = msg.id or ""
                if msg_id in seen:
                    continue
                seen.add(msg_id)
                console.print(
                    Panel(
                        Markdown(str(msg.content)),
                        title="[bold cyan]BankBuddy[/]",
                        border_style="cyan",
                    )
                )


def main() -> int:
    if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")):
        console.print("[red]Set ANTHROPIC_API_KEY or OPENAI_API_KEY in .env first.[/]")
        return 1

    graph, cm = build_graph_with_sqlite()
    try:
        thread_id = str(uuid.uuid4())
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

        for label, prompt in SCENARIOS:
            console.print(Rule(f"[bold yellow]Scenario: {label}[/]"))
            console.print(Panel(prompt, title="[bold green]User[/]", border_style="green"))

            seen: set[str] = set()
            events = graph.stream(
                {"messages": [HumanMessage(content=prompt)], "customer_id": "C-1001"},
                config=config,
                stream_mode="updates",
            )
            _print_assistant(events, seen)

            # If a fraud freeze got proposed and the graph paused, auto-approve.
            snap = graph.get_state(config)
            if "card_freeze_review" in snap.next:
                console.print(
                    Panel(
                        "[bold]Demo auto-approves the proposed card freeze.[/]\n"
                        f"Pending: {snap.values.get('pending_card_freeze')}",
                        title="🛑  HITL (auto-approved in demo)",
                        border_style="red",
                    )
                )
                events = graph.stream(None, config=config, stream_mode="updates")
                _print_assistant(events, seen)
    finally:
        cm.__exit__(None, None, None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
