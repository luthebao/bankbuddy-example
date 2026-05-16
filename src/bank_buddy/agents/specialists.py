"""Specialist agents.

Each specialist is a tiny ReAct loop built with `create_react_agent` — the
prebuilt helper that wires together: LLM → tool call → tool result → LLM …
until the LLM returns a final answer.

We wrap each ReAct agent in a *graph node* that:
  1. injects a specialist-specific system prompt,
  2. invokes the ReAct agent,
  3. appends the final assistant message back to the shared state.

This is the classic LangGraph "supervisor + workers" pattern.
"""

from __future__ import annotations

from functools import lru_cache
from typing import cast

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from bank_buddy.config import get_chat_model
from bank_buddy.rag.policy_retriever import COMPLIANCE_TOOLS
from bank_buddy.state import BankingState
from bank_buddy.tools.account_tools import ACCOUNT_TOOLS
from bank_buddy.tools.fraud_tools import FRAUD_TOOLS, propose_card_freeze
from bank_buddy.tools.loan_tools import LOAN_TOOLS

# Name of the card-freeze tool — captured once so the fraud-node loop can
# match tool calls by name without dereferencing `.name` on a function (which
# confuses static type checkers; the @tool decorator returns a Tool whose
# `.name` attribute is set at decoration time).
_FREEZE_TOOL_NAME = propose_card_freeze.name


# ── System prompts ────────────────────────────────────────────────────────────

ACCOUNT_SYSTEM = """You are the ACCOUNT specialist at the bank.
Use your tools to look up balances, transactions, and cards. Always address
the customer by name when you have it. The current customer's id is {cid}.
Keep responses tight: a one-line summary, then a short bullet list.
"""

FRAUD_SYSTEM = """You are the FRAUD INVESTIGATOR at the bank.

Follow these steps in order:
1. Call `analyze_transactions_for_fraud` on the customer's primary checking
   account (account id starts with `A-CHK-`).
2. If the recommendation is FREEZE_CARD_TIER_2, call `list_cards` to look up
   the customer's actual card_id — DO NOT invent one. Then call
   `propose_card_freeze` using that exact card_id with a one-sentence reason
   citing the top indicators. DO NOT pretend the freeze is done — the
   proposal will be reviewed by a human.
3. Explain to the customer in plain language WHY each transaction was
   flagged. Customer id: {cid}.
"""

LOAN_SYSTEM = """You are the LOAN ADVISOR at the bank.
Pull the customer's credit profile with your tool, then run `simulate_loan`
with the principal and term the user asked about. If they didn't specify,
suggest a sensible default ($15,000 / 36 months) and SAY that's a default.
Show the APR tier, monthly payment, and post-loan DTI. Never invent numbers.
Customer id: {cid}.
"""

COMPLIANCE_SYSTEM = """You are the COMPLIANCE OFFICER at the bank.
Use `search_bank_policy` to retrieve the relevant internal policy excerpt,
then answer the user's question by QUOTING from the retrieved policy and
citing the source filename. Never speculate beyond what the retrieved text
says. If the policy is silent on the question, say so plainly.
"""


# ── ReAct agent builders (lazy: model isn't created until first use) ────────


@lru_cache(maxsize=4)
def _specialist(name: str):
    """Build (once) a prebuilt ReAct agent with the right tools."""
    tools = {
        "account": ACCOUNT_TOOLS,
        "fraud": FRAUD_TOOLS,
        "loan": LOAN_TOOLS,
        "compliance": COMPLIANCE_TOOLS,
    }[name]
    return create_react_agent(get_chat_model(), tools=tools, name=f"{name}_agent")


# ── Graph node wrappers ───────────────────────────────────────────────────────


def _run(agent, system_template: str, state: BankingState) -> dict:
    cid = state.get("customer_id", "C-1001")
    system = SystemMessage(content=system_template.format(cid=cid))
    result = agent.invoke({"messages": [system, *state["messages"]]})
    # The ReAct agent returns the full message list; take just the new
    # assistant message at the end and append it to our shared state.
    final: AIMessage = result["messages"][-1]
    return {"messages": [final]}


def account_node(state: BankingState) -> dict:
    return _run(_specialist("account"), ACCOUNT_SYSTEM, state)


def loan_node(state: BankingState) -> dict:
    return _run(_specialist("loan"), LOAN_SYSTEM, state)


def compliance_node(state: BankingState) -> dict:
    return _run(_specialist("compliance"), COMPLIANCE_SYSTEM, state)


def fraud_node(state: BankingState) -> dict:
    """Fraud node also extracts any pending card-freeze proposal from the
    agent's tool calls and stashes it on state — the graph will then
    INTERRUPT for human approval before applying it.
    """
    cid = state.get("customer_id", "C-1001")
    system = SystemMessage(content=FRAUD_SYSTEM.format(cid=cid))
    result = _specialist("fraud").invoke({"messages": [system, *state["messages"]]})

    pending: dict | None = None
    for msg in result["messages"]:
        for tc in getattr(msg, "tool_calls", None) or []:
            if tc["name"] == _FREEZE_TOOL_NAME:
                pending = cast(dict, tc["args"])

    update: dict = {"messages": [result["messages"][-1]]}
    if pending:
        update["pending_card_freeze"] = pending
    return update
