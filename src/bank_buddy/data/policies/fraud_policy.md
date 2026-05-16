# Fraud Detection & Card Security Policy

## Suspicious Transaction Indicators

A transaction is considered HIGH RISK if **two or more** of the following are true:

- Amount exceeds USD 500 and the merchant is in a country the customer has
  not transacted with in the last 90 days.
- The transaction is card-not-present (CNP) and occurs between 00:00 and 05:00
  customer local time.
- Merchant category is one of: CRYPTO, GAMBLING, MONEY_TRANSFER, GIFT_CARD.
- More than three transactions to the same merchant within 60 minutes.
- A single transaction exceeds 25% of the account's average monthly debit volume.

## Card Freeze Procedure

- Tier-1 freeze (soft): blocks new authorizations, keeps recurring debits.
  May be applied automatically when ONE high-risk indicator is present.
- Tier-2 freeze (hard): blocks everything including recurring.
  **Always requires explicit human confirmation** from the customer or a
  fraud-ops officer. Document the indicators in the case notes.

## Customer Notification

On any freeze, send a push notification and SMS within 60 seconds. Include
the last 4 digits of the card, the merchant, and a one-tap link to
confirm/deny the transaction.

## Reversal & Chargeback Window

Disputes must be filed within 60 days of the statement date for consumer
accounts (Regulation E) and 120 days for credit cards (Regulation Z).
