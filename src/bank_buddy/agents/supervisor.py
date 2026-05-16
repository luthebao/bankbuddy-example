"""Supervisor agent.

Looks at the conversation so far and decides which specialist should handle
the *next* turn — or whether we're done and can return control to the user.

We use Pydantic structured output via the **function-calling** path, which
is the most portable: it works on OpenAI, Anthropic, and OpenAI-compatible
providers (Ollama, Groq, Together, …) that expose tool calling. The strict
JSON-schema `response_format` path is OpenAI-specific and Ollama silently
ignores it, so we opt out of it explicitly.

If the LLM still returns something unparseable (older models, quantized
runtimes, etc.) we fall back to a regex over the assistant's text — better
to make a reasonable guess than to crash the whole graph.
"""

from __future__ import annotations

import re
from typing import Literal, cast, get_args

from langchain_core.messages import AIMessage, SystemMessage
from pydantic import BaseModel, Field

from bank_buddy.config import get_chat_model
from bank_buddy.state import BankingState, SpecialistName

_CHOICES = get_args(SpecialistName)  # ("account","fraud","loan","compliance","FINISH")

SUPERVISOR_SYSTEM = """You are the SUPERVISOR of a multi-agent banking assistant.

Your only job is to read the conversation and decide which specialist should
handle the user's request next. Do not answer the user yourself.

Available specialists:
- account     → balances, recent transactions, card listings, statement info.
- fraud       → suspicious activity analysis, card freezes, dispute intake.
- loan        → loan eligibility, payment simulation, credit decisions.
- compliance  → questions about bank policy, AML/KYC, regulations, limits.
- FINISH      → the user's request has been fully answered. Return control to them.

Rules:
- Choose FINISH as soon as the most recent specialist has clearly answered.
- Do NOT bounce between specialists more than 4 times in one user turn.
- If unsure, prefer FINISH and let the user clarify.

You MUST call the `route` function with your choice. Do not reply in prose.
"""


class RoutingDecision(BaseModel):
    """The supervisor's choice of next worker."""

    next_agent: Literal["account", "fraud", "loan", "compliance", "FINISH"] = Field(
        description="Which specialist should run next, or FINISH to stop."
    )
    reasoning: str = Field(
        description="One-sentence justification (kept internal, never shown to user)."
    )


def _fallback_parse(text: str) -> str:
    """Last-ditch parser: pull the first specialist name we see in the text."""
    lowered = text.lower()
    for choice in _CHOICES:
        if re.search(rf"\b{re.escape(choice.lower())}\b", lowered):
            return choice
    return "FINISH"  # safe default — return control to the user


def supervisor_node(state: BankingState) -> dict:
    """Graph node: ask the LLM (via tool-calling) where to go next."""
    llm = get_chat_model(temperature=0)
    # method="function_calling" works on any provider that supports tool calls
    # (OpenAI, Anthropic, Ollama with tool-capable models like Gemma 4 / GPT-OSS).
    router = llm.with_structured_output(RoutingDecision, method="function_calling")
    messages = [SystemMessage(content=SUPERVISOR_SYSTEM), *state["messages"]]

    try:
        decision = cast(RoutingDecision, router.invoke(messages))
        return {"next_agent": decision.next_agent}
    except Exception:
        # Provider didn't honor tool calls (or returned malformed JSON).
        # Fall back to a plain-text ask + regex parse.
        raw = llm.invoke(messages)
        text = raw.content if isinstance(raw, AIMessage) else str(raw)
        return {"next_agent": _fallback_parse(str(text))}
