"""Tools exposed to the Fraud Investigator agent.

Note the asymmetry: `analyze_transactions_for_fraud` is read-only and runs
unattended, but `propose_card_freeze` is a STATE-CHANGING action. Instead of
mutating the DB directly it returns a *proposal* that the graph will
intercept and hand to a human for approval (HITL).
"""

from __future__ import annotations

from datetime import datetime

from langchain_core.tools import tool

from bank_buddy.data import mock_db
from bank_buddy.tools.account_tools import list_cards  # re-export for fraud agent

HIGH_RISK_CATEGORIES = {"CRYPTO", "GAMBLING", "MONEY_TRANSFER", "GIFT_CARD"}
SAFE_COUNTRY = "US"


@tool
def analyze_transactions_for_fraud(account_id: str) -> dict:
    """Score recent transactions for fraud risk using bank-policy heuristics.

    Returns a list of suspicious transactions with the indicators that fired,
    and an overall recommendation.
    """
    txns = mock_db.get_transactions(account_id, limit=30)
    flagged = []
    for t in txns:
        reasons = []
        hour = datetime.fromisoformat(t["timestamp"]).hour
        amt = abs(t["amount"])
        if t["country"] != SAFE_COUNTRY and amt > 500 and t["amount"] < 0:
            reasons.append(f"Foreign merchant in {t['country']} for ${amt:.2f}")
        if not t["is_card_present"] and 0 <= hour < 5 and t["amount"] < 0:
            reasons.append(f"Card-not-present transaction at {hour:02d}:00 local")
        if t["category"] in HIGH_RISK_CATEGORIES:
            reasons.append(f"High-risk merchant category: {t['category']}")
        if reasons:
            flagged.append({**t, "reasons": reasons, "risk": len(reasons)})

    flagged.sort(key=lambda f: f["risk"], reverse=True)
    return {
        "flagged_count": len(flagged),
        "flagged": flagged,
        "recommendation": (
            "FREEZE_CARD_TIER_2" if any(f["risk"] >= 2 for f in flagged)
            else "MONITOR" if flagged
            else "OK"
        ),
    }


@tool
def propose_card_freeze(card_id: str, reason: str) -> dict:
    """Propose a Tier-2 freeze on a card. Does NOT execute — returns a proposal
    that requires explicit human approval before being applied.

    Args:
        card_id: The card to freeze, e.g. "CARD-9001".
        reason: Short justification (will be shown to the human approver).
    """
    return {
        "action": "FREEZE_CARD_TIER_2",
        "card_id": card_id,
        "reason": reason,
        "status": "PENDING_HUMAN_APPROVAL",
    }


FRAUD_TOOLS = [analyze_transactions_for_fraud, list_cards, propose_card_freeze]
