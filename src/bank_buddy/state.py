"""Shared graph state.

Every node in the LangGraph reads and writes this TypedDict.
The `messages` field uses `add_messages` reducer so new messages are appended
instead of overwriting the list — this is the canonical LangGraph chat pattern.

We use `Required` / `NotRequired` (rather than `total=False`) so the type
checker knows that `messages` is always present while the optional fields
may not be set yet.
"""

from __future__ import annotations

from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

# Specialist agents the supervisor can dispatch to.
SpecialistName = Literal["account", "fraud", "loan", "compliance", "FINISH"]


class BankingState(TypedDict):
    # Chat history (reducer = append, not replace). Always present.
    messages: Annotated[list[BaseMessage], add_messages]

    # Who is the user? In a real bank this comes from auth; here we
    # default to a fixed customer for the demo.
    customer_id: NotRequired[str]

    # Supervisor's most recent routing decision. Set by `supervisor_node`
    # before the conditional edge fires.
    next_agent: NotRequired[SpecialistName]

    # When the fraud agent wants to freeze a card we stash the proposed
    # action here and INTERRUPT the graph so a human can approve / deny.
    pending_card_freeze: NotRequired[dict | None]
