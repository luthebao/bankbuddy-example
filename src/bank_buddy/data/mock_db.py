"""In-memory mock banking database.

In a real bank this would be a CORE banking system call (Temenos, Finacle,
FIS, custom Java monolith, etc). For learning purposes everything is a dict.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TypedDict


class Customer(TypedDict):
    customer_id: str
    name: str
    email: str
    credit_score: int
    annual_income: float
    employment_years: int
    existing_debt: float


class Account(TypedDict):
    account_id: str
    customer_id: str
    type: str  # CHECKING | SAVINGS
    balance: float
    currency: str


class Card(TypedDict):
    card_id: str
    customer_id: str
    last4: str
    status: str  # ACTIVE | FROZEN | CANCELLED


class Transaction(TypedDict):
    txn_id: str
    account_id: str
    timestamp: str
    amount: float  # negative = debit, positive = credit
    merchant: str
    category: str
    country: str
    is_card_present: bool


# ── Seed data ─────────────────────────────────────────────────────────────────

CUSTOMERS: dict[str, Customer] = {
    "C-1001": {
        "customer_id": "C-1001",
        "name": "Hoang Thi Tra",
        "email": "hoangthitra45@gmail.com",
        "credit_score": 745,
        "annual_income": 95_000.0,
        "employment_years": 5,
        "existing_debt": 12_000.0,
    },
}

ACCOUNTS: dict[str, Account] = {
    "A-CHK-1001": {
        "account_id": "A-CHK-1001",
        "customer_id": "C-1001",
        "type": "CHECKING",
        "balance": 7_420.55,
        "currency": "USD",
    },
    "A-SAV-1001": {
        "account_id": "A-SAV-1001",
        "customer_id": "C-1001",
        "type": "SAVINGS",
        "balance": 38_900.10,
        "currency": "USD",
    },
}

CARDS: dict[str, Card] = {
    "CARD-9001": {
        "card_id": "CARD-9001",
        "customer_id": "C-1001",
        "last4": "4242",
        "status": "ACTIVE",
    },
}


def _ts(days_ago: int, hour: int = 12) -> str:
    return (
        (datetime.now() - timedelta(days=days_ago))
        .replace(hour=hour, minute=0, second=0, microsecond=0)
        .isoformat()
    )


TRANSACTIONS: list[Transaction] = [
    {
        "txn_id": "T-1",
        "account_id": "A-CHK-1001",
        "timestamp": _ts(0, 9),
        "amount": -4.75,
        "merchant": "Starbucks",
        "category": "DINING",
        "country": "US",
        "is_card_present": True,
    },
    {
        "txn_id": "T-2",
        "account_id": "A-CHK-1001",
        "timestamp": _ts(0, 11),
        "amount": -52.30,
        "merchant": "Whole Foods",
        "category": "GROCERY",
        "country": "US",
        "is_card_present": True,
    },
    {
        "txn_id": "T-3",
        "account_id": "A-CHK-1001",
        "timestamp": _ts(0, 14),
        "amount": -1299.00,
        "merchant": "Apple Store",
        "category": "ELECTRONICS",
        "country": "US",
        "is_card_present": True,
    },
    # ── Suspicious cluster: foreign, large, card-not-present, late at night ──
    {
        "txn_id": "T-4",
        "account_id": "A-CHK-1001",
        "timestamp": _ts(0, 2),
        "amount": -899.00,
        "merchant": "luxe-bags.ru",
        "category": "RETAIL",
        "country": "RU",
        "is_card_present": False,
    },
    {
        "txn_id": "T-5",
        "account_id": "A-CHK-1001",
        "timestamp": _ts(0, 2),
        "amount": -2_400.00,
        "merchant": "crypto-bridge.io",
        "category": "CRYPTO",
        "country": "MT",
        "is_card_present": False,
    },
    {
        "txn_id": "T-6",
        "account_id": "A-CHK-1001",
        "timestamp": _ts(0, 3),
        "amount": -3_150.00,
        "merchant": "luxe-bags.ru",
        "category": "RETAIL",
        "country": "RU",
        "is_card_present": False,
    },
    # Older normal activity
    {
        "txn_id": "T-7",
        "account_id": "A-CHK-1001",
        "timestamp": _ts(3, 10),
        "amount": 4_200.00,
        "merchant": "Payroll - Acme Corp",
        "category": "INCOME",
        "country": "US",
        "is_card_present": False,
    },
    {
        "txn_id": "T-8",
        "account_id": "A-CHK-1001",
        "timestamp": _ts(5, 19),
        "amount": -85.10,
        "merchant": "Shell",
        "category": "FUEL",
        "country": "US",
        "is_card_present": True,
    },
]


# ── Accessor helpers (used by tools) ──────────────────────────────────────────


def get_customer(customer_id: str) -> Customer | None:
    return CUSTOMERS.get(customer_id)


def get_accounts_for(customer_id: str) -> list[Account]:
    return [a for a in ACCOUNTS.values() if a["customer_id"] == customer_id]


def get_cards_for(customer_id: str) -> list[Card]:
    return [c for c in CARDS.values() if c["customer_id"] == customer_id]


def get_transactions(account_id: str, limit: int = 20) -> list[Transaction]:
    return sorted(
        [t for t in TRANSACTIONS if t["account_id"] == account_id],
        key=lambda t: t["timestamp"],
        reverse=True,
    )[:limit]


def set_card_status(card_id: str, status: str) -> Card | None:
    """Update the card status. Returns the updated card, or None if the card
    id is unknown — keeps the graph from crashing if an upstream agent
    hallucinated a card id.
    """
    card = CARDS.get(card_id)
    if card is None:
        return None
    card["status"] = status
    return card
