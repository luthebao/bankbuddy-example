"""Tools exposed to the Loan Advisor agent."""

from __future__ import annotations

from langchain_core.tools import tool

from bank_buddy.data import mock_db


def _monthly_payment(principal: float, apr: float, months: int) -> float:
    r = apr / 12
    if r == 0:
        return principal / months
    return principal * (r * (1 + r) ** months) / ((1 + r) ** months - 1)


@tool
def get_customer_credit_profile(customer_id: str) -> dict:
    """Pull the underwriting-relevant fields for a customer."""
    c = mock_db.get_customer(customer_id)
    if not c:
        return {"error": f"No customer {customer_id}"}
    monthly_income = c["annual_income"] / 12
    monthly_debt = c["existing_debt"] / 12  # rough placeholder
    return {
        "customer_id": c["customer_id"],
        "credit_score": c["credit_score"],
        "annual_income": c["annual_income"],
        "monthly_income": round(monthly_income, 2),
        "employment_years": c["employment_years"],
        "existing_debt": c["existing_debt"],
        "current_dti_estimate": round(monthly_debt / monthly_income, 3),
    }


@tool
def simulate_loan(
    customer_id: str,
    principal: float,
    term_months: int,
) -> dict:
    """Run a what-if loan calc using bank policy: tier the rate by credit
    score, compute monthly payment, and check DTI.
    """
    c = mock_db.get_customer(customer_id)
    if not c:
        return {"error": f"No customer {customer_id}"}

    score = c["credit_score"]
    if score < 680:
        return {"decision": "DECLINE", "reason": "Credit score below 680 floor"}

    if score >= 760:
        apr = 0.0799 if term_months == 36 else 0.0899
        tier = "Prime"
    elif score >= 720:
        apr = 0.0999 if term_months == 36 else 0.1099
        tier = "Near-prime"
    else:
        apr = 0.1299 if term_months == 36 else 0.1399
        tier = "Standard"

    payment = _monthly_payment(principal, apr, term_months)
    monthly_income = c["annual_income"] / 12
    monthly_debt = c["existing_debt"] / 12
    new_dti = (monthly_debt + payment) / monthly_income
    max_principal = min(5 * monthly_income, 100_000)

    decision = "APPROVE"
    notes = []
    if new_dti > 0.43:
        decision = "DECLINE"
        notes.append(f"Post-loan DTI {new_dti:.2%} exceeds 43% policy cap.")
    if principal > max_principal:
        decision = "DECLINE"
        notes.append(
            f"Requested principal ${principal:,.0f} exceeds max "
            f"${max_principal:,.0f} (5× monthly income, capped at $100k)."
        )

    return {
        "decision": decision,
        "tier": tier,
        "apr": apr,
        "term_months": term_months,
        "monthly_payment": round(payment, 2),
        "post_loan_dti": round(new_dti, 3),
        "max_eligible_principal": round(max_principal, 2),
        "notes": notes,
    }


LOAN_TOOLS = [get_customer_credit_profile, simulate_loan]
