"""Wire the supervisor + specialists into a single LangGraph workflow.

Flow:

      ┌───────────┐
      │ supervisor│◄──────────────────────────┐
      └─────┬─────┘                           │
            │ conditional edge on next_agent  │
   ┌────────┼─────────┬──────────┬────────────┤
   ▼        ▼         ▼          ▼            │
 account  fraud     loan     compliance       │
            │                                 │
            ▼ (if proposed freeze)            │
   ┌────────────────────┐                     │
   │ card_freeze_review │   ←── INTERRUPT     │
   └────────┬───────────┘    (human approves) │
            └─────────────────────────────────┘
            (otherwise specialists loop back to supervisor)

When supervisor picks FINISH we end the graph and return to the user.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from bank_buddy.agents.specialists import (
    account_node,
    compliance_node,
    fraud_node,
    loan_node,
)
from bank_buddy.agents.supervisor import supervisor_node
from bank_buddy.config import CHECKPOINT_DB
from bank_buddy.data import mock_db
from bank_buddy.state import BankingState

# ── Card-freeze HITL node ─────────────────────────────────────────────────────


def card_freeze_review_node(state: BankingState) -> dict:
    """Applies a card freeze that a human has just approved.

    The graph is configured with `interrupt_before=["card_freeze_review"]`,
    so execution STOPS the first time we try to enter this node. The CLI
    inspects state, asks the user, and then either:
      * resumes the graph (interpreting the resume as approval), or
      * patches state to clear `pending_card_freeze` (a denial) before
        resuming.
    """
    pending = state.get("pending_card_freeze")
    if not pending:
        return {}
    updated = mock_db.set_card_status(pending["card_id"], "FROZEN")
    if updated is None:
        msg = AIMessage(
            content=(
                f"⚠️  Could not freeze card `{pending['card_id']}` — no such "
                "card on file. Please double-check the card ID."
            )
        )
    else:
        msg = AIMessage(
            content=(
                f"✅ Card ending in {updated['last4']} has been frozen.\n"
                f"Reason logged: {pending['reason']}\n"
                "A replacement card will be issued within 3 business days."
            )
        )
    return {"messages": [msg], "pending_card_freeze": None}


# ── Routing ───────────────────────────────────────────────────────────────────


def _route_from_supervisor(state: BankingState) -> str:
    # Supervisor always sets this; default to FINISH defensively if not.
    return state.get("next_agent", "FINISH")


def _route_after_fraud(state: BankingState) -> str:
    """If the fraud agent proposed a freeze, divert to HITL; otherwise loop."""
    if state.get("pending_card_freeze"):
        return "card_freeze_review"
    return "supervisor"


# ── Graph assembly ────────────────────────────────────────────────────────────


def build_graph(checkpointer=None):
    g = StateGraph(BankingState)

    g.add_node("supervisor", supervisor_node)
    g.add_node("account", account_node)
    g.add_node("fraud", fraud_node)
    g.add_node("loan", loan_node)
    g.add_node("compliance", compliance_node)
    g.add_node("card_freeze_review", card_freeze_review_node)

    g.add_edge(START, "supervisor")

    # Supervisor → one of the specialists (or END)
    g.add_conditional_edges(
        "supervisor",
        _route_from_supervisor,
        {
            "account": "account",
            "fraud": "fraud",
            "loan": "loan",
            "compliance": "compliance",
            "FINISH": END,
        },
    )

    # Most specialists loop back to the supervisor after speaking.
    g.add_edge("account", "supervisor")
    g.add_edge("loan", "supervisor")
    g.add_edge("compliance", "supervisor")

    # Fraud may detour through HITL approval.
    g.add_conditional_edges(
        "fraud",
        _route_after_fraud,
        {"card_freeze_review": "card_freeze_review", "supervisor": "supervisor"},
    )
    g.add_edge("card_freeze_review", "supervisor")

    return g.compile(
        checkpointer=checkpointer,
        interrupt_before=["card_freeze_review"],
    )


# ── Convenience: build with the default SQLite checkpointer ──────────────────


def build_graph_with_sqlite():
    """Return (graph, context-manager). Caller is responsible for `with`-ing
    the saver so the SQLite connection is closed cleanly.
    """
    cm = SqliteSaver.from_conn_string(CHECKPOINT_DB)
    saver = cm.__enter__()
    return build_graph(checkpointer=saver), cm
