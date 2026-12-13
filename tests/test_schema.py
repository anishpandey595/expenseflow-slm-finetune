"""Exhaustive tests for src/schema.py (Pydantic v2 validation & JSON repair)."""

from __future__ import annotations

import json
import pytest
from pydantic import ValidationError

from src.schema import (
    ExpenseExtraction,
    parse_llm_output,
    repair_and_parse_json,
)


@pytest.mark.parametrize(
    ("raw_amount", "expected_amount"),
    [
        (450, 450.0),
        (450.5, 450.5),
        ("450", 450.0),
        ("Rs. 1,249.50", 1249.5),
        ("INR 12,499.00", 12499.0),
        ("₹ 51.00", 51.0),
        ("  1,00,000.25 ", 100000.25),
        ("99.999", 100.0),
    ],
)
def test_valid_amount_coercion(raw_amount, expected_amount):
    model = ExpenseExtraction(
        is_transaction=True,
        type="debit",
        amount=raw_amount,
        merchant="Zomato",
        category="Food",
        payment_mode="UPI",
    )
    assert model.amount == expected_amount


@pytest.mark.parametrize("bad_amount", [0, 0.0, -50.0, True, float("nan"), float("inf"), "abc", ""])
def test_invalid_amount_for_debit_raises(bad_amount):
    with pytest.raises((ValidationError, ValueError)):
        ExpenseExtraction(
            is_transaction=True,
            type="debit",
            amount=bad_amount,
            merchant="Zomato",
            category="Food",
            payment_mode="UPI",
        )


@pytest.mark.parametrize(
    ("raw_currency", "expected_currency"),
    [
        ("INR", "INR"),
        ("rs", "INR"),
        ("Rs.", "INR"),
        ("₹", "INR"),
        ("rupees", "INR"),
        ("usd", "USD"),
        ("$", "USD"),
        ("EUR", "EUR"),
        ("£", "GBP"),
        (None, "INR"),
        ("", "INR"),
    ],
)
def test_currency_normalization(raw_currency, expected_currency):
    model = ExpenseExtraction(
        is_transaction=True,
        type="debit",
        amount=100.0,
        currency=raw_currency,
    )
    assert model.currency == expected_currency


@pytest.mark.parametrize("bad_currency", ["JPY", "BTC", "AUD", "XYZ"])
def test_invalid_currency_rejected(bad_currency):
    with pytest.raises(ValidationError):
        ExpenseExtraction(
            is_transaction=True,
            type="debit",
            amount=100.0,
            currency=bad_currency,
        )


@pytest.mark.parametrize(
    ("raw_cat", "expected_cat"),
    [
        ("food", "Food"),
        ("GROCERIES", "Groceries"),
        ("transport", "Transport"),
        ("Shopping", "Shopping"),
        ("bills", "Bills"),
        ("entertainment", "Entertainment"),
        ("health", "Health"),
        ("education", "Education"),
        ("transfer", "Transfer"),
        ("salary", "Salary"),
        ("refund", "Refund"),
        ("other", "Other"),
        ("", None),
        (None, None),
    ],
)
def test_category_normalization(raw_cat, expected_cat):
    model = ExpenseExtraction(
        is_transaction=True,
        type="debit",
        amount=250.0,
        category=raw_cat,
    )
    assert model.category == expected_cat


@pytest.mark.parametrize(
    ("raw_mode", "expected_mode"),
    [
        ("upi", "UPI"),
        ("GPay", "UPI"),
        ("PhonePe", "UPI"),
        ("Paytm", "UPI"),
        ("card", "Card"),
        ("Credit Card", "Card"),
        ("debit_card", "Card"),
        ("net banking", "NetBanking"),
        ("IMPS", "BankTransfer"),
        ("NEFT", "BankTransfer"),
        ("wallet", "Wallet"),
        ("cash", "Cash"),
        ("unknown", "Unknown"),
    ],
)
def test_payment_mode_normalization(raw_mode, expected_mode):
    model = ExpenseExtraction(
        is_transaction=True,
        type="debit",
        amount=150.0,
        payment_mode=raw_mode,
    )
    assert model.payment_mode == expected_mode


@pytest.mark.parametrize("txn_type", ["debit", "credit", "refund"])
def test_transaction_type_requires_is_transaction_true(txn_type):
    with pytest.raises(ValidationError):
        ExpenseExtraction(is_transaction=False, type=txn_type, amount=100.0)


def test_ignore_type_requires_is_transaction_false_and_null_amount():
    with pytest.raises(ValidationError):
        ExpenseExtraction(is_transaction=True, type="ignore", amount=None)
    with pytest.raises(ValidationError):
        ExpenseExtraction(is_transaction=False, type="ignore", amount=100.0)


def test_account_hint_rejects_raw_10_digit_phone():
    synthetic_phone = "98765" + "43210"
    with pytest.raises(ValidationError):
        ExpenseExtraction(
            is_transaction=True,
            type="debit",
            amount=100.0,
            account_hint=synthetic_phone,
        )


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        ExpenseExtraction(
            is_transaction=True,
            type="debit",
            amount=100.0,
            unexpected_key="bad",
        )


@pytest.mark.parametrize(
    "raw_output",
    [
        '{"is_transaction": true, "type": "debit", "amount": 450, "currency": "INR", "merchant": "Zomato", "category": "Food", "payment_mode": "UPI", "account_hint": "XX1234", "confidence": 0.95}',
        '```json\n{"is_transaction": true, "type": "debit", "amount": "Rs. 450.00", "currency": "INR", "merchant": "Zomato", "category": "food", "payment_mode": "gpay", "account_hint": null, "confidence": 0.91}\n```',
        'Here is the extracted JSON:\n```\n{"is_transaction": true, "type": "debit", "amount": 450, "currency": "INR", "merchant": "Zomato", "category": "Food", "payment_mode": "UPI", "account_hint": "XX1234", "confidence": 0.95,}\n```\nDone!',
        "{'is_transaction': True, 'type': 'debit', 'amount': 450, 'currency': 'INR', 'merchant': 'Zomato', 'category': 'Food', 'payment_mode': 'UPI', 'account_hint': None, 'confidence': 0.9}",
    ],
)
def test_repair_and_parse_valid_variants(raw_output):
    parsed, meta = repair_and_parse_json(raw_output)
    assert meta["valid"] is True
    assert parsed is not None
    assert parsed.is_transaction is True
    assert parsed.amount == 450.0
    assert parsed.merchant == "Zomato"


def test_repair_and_parse_ignore_coercion():
    raw = '{"is_transaction": "false", "type": "IGNORE", "amount": null, "currency": "INR", "confidence": 0.98}'
    parsed = parse_llm_output(raw)
    assert parsed is not None
    assert parsed.is_transaction is False
    assert parsed.type == "ignore"
    assert parsed.amount is None


@pytest.mark.parametrize(
    "garbage",
    [
        "",
        "   ",
        "No JSON here at all",
        "{not valid json: ???}",
        '{"is_transaction": true, "type": "debit", "amount": -10}',
        '{"is_transaction": true}',
    ],
)
def test_parse_llm_output_returns_none_on_invalid(garbage):
    assert parse_llm_output(garbage) is None


def test_canonical_json_round_trip():
    orig = ExpenseExtraction(
        is_transaction=True,
        type="refund",
        amount=649.5,
        currency="INR",
        merchant="Amazon India",
        category="Refund",
        payment_mode="UPI",
        account_hint="XX4412",
        confidence=0.94,
    )
    reloaded = ExpenseExtraction.model_validate(json.loads(orig.to_canonical_json()))
    assert reloaded == orig


@pytest.mark.parametrize(
    ("conf_in", "conf_out"),
    [
        (0.0, 0.0),
        (1.0, 1.0),
        (0.87654, 0.8765),
        (None, 0.85),
        ("", 0.85),
    ],
)
def test_confidence_valid_bounds(conf_in, conf_out):
    model = ExpenseExtraction(is_transaction=True, type="debit", amount=50.0, confidence=conf_in)
    assert model.confidence == conf_out


@pytest.mark.parametrize("bad_conf", [-0.01, 1.01, float("nan"), float("inf")])
def test_confidence_out_of_bounds_raises(bad_conf):
    with pytest.raises((ValidationError, ValueError)):
        ExpenseExtraction(is_transaction=True, type="debit", amount=50.0, confidence=bad_conf)


@pytest.mark.parametrize(
    ("raw_merchant", "expected_merchant"),
    [
        ("  Zomato   India  ", "Zomato India"),
        ("\tShree  Balaji\nMedical ", "Shree Balaji Medical"),
        ("   ", None),
        (None, None),
    ],
)
def test_merchant_whitespace_normalization(raw_merchant, expected_merchant):
    model = ExpenseExtraction(is_transaction=True, type="debit", amount=50.0, merchant=raw_merchant)
    assert model.merchant == expected_merchant


@pytest.mark.parametrize("bool_str", ["true", "True", "1", "yes"])
def test_string_boolean_coercion_true(bool_str):
    raw = json.dumps(
        {
            "is_transaction": bool_str,
            "type": "debit",
            "amount": 120,
            "currency": "INR",
            "merchant": "Swiggy",
            "category": "Food",
            "payment_mode": "UPI",
        }
    )
    parsed = parse_llm_output(raw)
    assert parsed is not None
    assert parsed.is_transaction is True

