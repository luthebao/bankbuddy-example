"""Rich-powered REPL for chatting with BankBuddy.

Demonstrates two LangGraph runtime concepts at once:
1. **Thread-scoped persistence** — every turn uses the same `thread_id`, so
   the SqliteSaver checkpointer remembers the conversation across runs.
2. **Resumable interrupts** — when the fraud agent proposes a card freeze
   the graph stops *before* the apply node. We re-invoke with `None` as
   input to resume, or patch state to deny.
"""

from __future__ import annotations

import sys
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt

from bank_buddy.graph import build_graph_with_sqlite

console = Console()

WELCOME = """
# 🏦  BankBuddy — Multi-Agent Banking Assistant

I can help with:
- **Accounts** — "What's my balance?", "Show recent transactions"
- **Fraud** — "Anything weird on my account lately?"
- **Loans** — "Can I get a $20k loan over 5 years?"
- **Compliance** — "What's the daily wire limit?", "When do I need to file a SAR?"

Type `quit` or Ctrl-D to exit. Conversation memory is persisted to SQLite.
"""


def _render_assistant_messages(events, seen_ids: set[str]) -> None:
    """Stream new AI messages as they appear (skipping ones we've shown)."""
    for ev in events:
        # Normalize: some LangGraph versions yield tuples at interrupt
        # boundaries instead of the usual {node: update} dict.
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
                if not isinstance(msg, AIMessage):
                    continue
                msg_id = msg.id or ""
                if msg_id in seen_ids:
                    continue
                seen_ids.add(msg_id)
                if msg.content and not msg.tool_calls:
                    console.print(
                        Panel(
                            Markdown(str(msg.content)),
                            title="[bold cyan]BankBuddy[/]",
                            border_style="cyan",
                        )
                    )


def _handle_interrupt_if_any(graph, config) -> None:
    """If the graph stopped before card_freeze_review, ask the human."""
    snapshot = graph.get_state(config)
    if "card_freeze_review" not in snapshot.next:
        return  # nothing pending

    pending = snapshot.values.get("pending_card_freeze") or {}
    console.print(
        Panel.fit(
            f"[bold red]ACTION REQUIRES HUMAN APPROVAL[/bold red]\n"
            f"Proposed: FREEZE card [bold]{pending.get('card_id')}[/bold]\n"
            f"Reason: {pending.get('reason')}",
            border_style="red",
            title="🛑  Human-in-the-Loop",
        )
    )
    approve = Confirm.ask("Approve the card freeze?", default=False)

    if approve:
        # Resume from the interrupt — running the freeze node next.
        events = graph.stream(None, config=config, stream_mode="updates")
    else:
        # Deny: clear the pending action, drop a denial message, resume.
        graph.update_state(
            config,
            {
                "pending_card_freeze": None,
                "messages": [
                    AIMessage(content="🚫 Card freeze denied by user. No changes made.")
                ],
            },
        )
        events = graph.stream(None, config=config, stream_mode="updates")

    seen: set[str] = set()
    _render_assistant_messages(events, seen)


def chat_loop() -> None:
    graph, cm = build_graph_with_sqlite()
    try:
        console.print(Markdown(WELCOME))
        thread_id = str(uuid.uuid4())
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

        while True:
            try:
                user_input = Prompt.ask("[bold green]You[/]")
            except (EOFError, KeyboardInterrupt):
                console.print("\nGoodbye!")
                break
            if user_input.strip().lower() in {"quit", "exit", ":q"}:
                console.print("Goodbye!")
                break
            if not user_input.strip():
                continue

            seen: set[str] = set()
            events = graph.stream(
                {
                    "messages": [HumanMessage(content=user_input)],
                    "customer_id": "C-1001",
                },
                config=config,
                stream_mode="updates",
            )
            _render_assistant_messages(events, seen)
            _handle_interrupt_if_any(graph, config)
    finally:
        cm.__exit__(None, None, None)


def main() -> int:
    try:
        chat_loop()
    except Exception:  # pragma: no cover
        console.print_exception()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
