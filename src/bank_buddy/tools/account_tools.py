"""Tools exposed to the Account agent.

Each `@tool` becomes a callable the LLM can invoke. The docstring is the
description the LLM sees — write it like API documentation for the model.
"""

from __future__ import annotations

from langchain_core.tools import tool

from bank_buddy.data import mock_db


@tool
def get_account_summary(customer_id: str) -> dict:
    """Return all of a customer's accounts with current balances.

    Args:
        customer_id: The bank-internal customer identifier, e.g. "C-1001".
    """
    customer = mock_db.get_customer(customer_id)
    if not customer:
        return {"error": f"No customer found with id {customer_id}"}
    return {
        "customer": {"id": customer["customer_id"], "name": customer["name"]},
        "accounts": mock_db.get_accounts_for(customer_id),
    }


@tool
def list_recent_transactions(account_id: str, limit: int = 10) -> list[mock_db.Transaction]:
    """List the most recent transactions for an account, newest first.

    Args:
        account_id: Account identifier, e.g. "A-CHK-1001".
        limit: Maximum number of transactions to return.
    """
    return mock_db.get_transactions(account_id, limit=limit)


@tool
def list_cards(customer_id: str) -> list[mock_db.Card]:
    """List the cards on file for a customer (last-4 masked, status included)."""
    return mock_db.get_cards_for(customer_id)


ACCOUNT_TOOLS = [get_account_summary, list_recent_transactions, list_cards]
