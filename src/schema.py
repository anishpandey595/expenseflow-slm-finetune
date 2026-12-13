"""Strict Pydantic v2 schema and deterministic JSON parser/repairer for ExpenseFlow SLM."""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TransactionType = Literal["debit", "credit", "refund", "ignore"]
CurrencyCode = Literal["INR", "USD", "EUR", "GBP"]
ExpenseCategory = Literal[
    "Food",
    "Groceries",
    "Transport",
    "Shopping",
    "Bills",
    "Entertainment",
    "Health",
    "Education",
    "Transfer",
    "Salary",
    "Refund",
    "Other",
]
PaymentMode = Literal[
    "UPI",
    "Card",
    "NetBanking",
    "Wallet",
    "Cash",
    "BankTransfer",
    "Unknown",
]

VALID_CATEGORIES: tuple[str, ...] = (
    "Food",
    "Groceries",
    "Transport",
    "Shopping",
    "Bills",
    "Entertainment",
    "Health",
    "Education",
    "Transfer",
    "Salary",
    "Refund",
    "Other",
)

VALID_PAYMENT_MODES: tuple[str, ...] = (
    "UPI",
    "Card",
    "NetBanking",
    "Wallet",
    "Cash",
    "BankTransfer",
    "Unknown",
)

_CATEGORY_LOOKUP = {c.lower(): c for c in VALID_CATEGORIES}
_PAYMENT_MODE_LOOKUP = {m.lower(): m for m in VALID_PAYMENT_MODES}
_PAYMENT_MODE_ALIASES = {
    "upi": "UPI",
    "gpay": "UPI",
    "phonepe": "UPI",
    "paytm": "UPI",
    "bhim": "UPI",
    "card": "Card",
    "credit card": "Card",
    "debit card": "Card",
    "credit_card": "Card",
    "debit_card": "Card",
    "netbanking": "NetBanking",
    "net banking": "NetBanking",
    "net_banking": "NetBanking",
    "imps": "BankTransfer",
    "neft": "BankTransfer",
    "rtgs": "BankTransfer",
    "banktransfer": "BankTransfer",
    "bank transfer": "BankTransfer",
    "bank_transfer": "BankTransfer",
    "wallet": "Wallet",
    "cash": "Cash",
    "unknown": "Unknown",
}
_CURRENCY_ALIASES = {
    "inr": "INR",
    "rs": "INR",
    "rs.": "INR",
    "₹": "INR",
    "rupees": "INR",
    "usd": "USD",
    "$": "USD",
    "eur": "EUR",
    "€": "EUR",
    "gbp": "GBP",
    "£": "GBP",
}

SYSTEM_PROMPT = (
    "You are ExpenseFlow AI, a strict financial SMS and Hinglish expense parser. "
    "Extract structured transaction data as a single valid JSON object with keys: "
    "is_transaction, type (debit|credit|refund|ignore), amount, currency, merchant, "
    "category, payment_mode, account_hint, confidence. "
    "Reject OTPs, promotional offers, balance inquiries, and non-transaction spam with "
    "is_transaction=false, type='ignore', amount=null. Output JSON only."
)


class ExpenseExtraction(BaseModel):
    """Strict schema for parsed Indian UPI/Bank SMS and Hinglish expense logs."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    is_transaction: bool
    type: TransactionType
    amount: float | None = Field(default=None)
    currency: CurrencyCode = Field(default="INR")
    merchant: str | None = Field(default=None, max_length=80)
    category: ExpenseCategory | None = Field(default=None)
    payment_mode: PaymentMode | None = Field(default=None)
    account_hint: str | None = Field(default=None, max_length=24)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)

    @field_validator("amount", mode="before")
    @classmethod
    def _coerce_amount(cls, value: Any) -> float | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            raise ValueError("amount cannot be a boolean")
        if isinstance(value, (int, float)):
            num = float(value)
        elif isinstance(value, str):
            cleaned = re.sub(r"(?i)(?:rs\.?|inr|usd|eur|gbp|₹|\$|€|£|,|\s)", "", value.strip())
            if not cleaned:
                return None
            num = float(cleaned)
        else:
            raise ValueError(f"Unsupported amount type: {type(value).__name__}")

        if not math.isfinite(num):
            raise ValueError("amount must be finite")
        return round(num, 2)

    @field_validator("type", mode="before")
    @classmethod
    def _normalize_type(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("currency", mode="before")
    @classmethod
    def _normalize_currency(cls, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            return "INR"
        if isinstance(value, str):
            key = value.strip().lower()
            return _CURRENCY_ALIASES.get(key, value.strip().upper())
        return value

    @field_validator("merchant", "account_hint", mode="before")
    @classmethod
    def _clean_optional_text(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = re.sub(r"\s+", " ", str(value)).strip()
        return text if text else None

    @field_validator("category", mode="before")
    @classmethod
    def _normalize_category(cls, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if isinstance(value, str):
            key = value.strip().lower()
            if key in _CATEGORY_LOOKUP:
                return _CATEGORY_LOOKUP[key]
        return value

    @field_validator("payment_mode", mode="before")
    @classmethod
    def _normalize_payment_mode(cls, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if isinstance(value, str):
            key = value.strip().lower()
            if key in _PAYMENT_MODE_LOOKUP:
                return _PAYMENT_MODE_LOOKUP[key]
            if key in _PAYMENT_MODE_ALIASES:
                return _PAYMENT_MODE_ALIASES[key]
        return value

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_confidence(cls, value: Any) -> float:
        if value is None or value == "":
            return 0.85
        num = float(value)
        if not math.isfinite(num):
            raise ValueError("confidence must be finite")
        return round(num, 4)

    @model_validator(mode="after")
    def _validate_transaction_consistency(self) -> "ExpenseExtraction":
        if self.type == "ignore":
            if self.is_transaction:
                raise ValueError("type='ignore' requires is_transaction=False")
            if self.amount is not None:
                raise ValueError("type='ignore' requires amount=None")
        else:
            if not self.is_transaction:
                raise ValueError(f"type='{self.type}' requires is_transaction=True")
            if self.amount is None or self.amount <= 0.0:
                raise ValueError(f"type='{self.type}' requires a positive amount > 0")

        if self.account_hint and re.search(r"(?<!\d)[6-9]\d{9}(?!\d)", self.account_hint):
            raise ValueError("account_hint must not contain a raw 10-digit phone number")
        return self

    def to_canonical_dict(self) -> dict[str, Any]:
        """Return JSON-serializable dict with deterministic key order."""
        return self.model_dump()

    def to_canonical_json(self) -> str:
        """Return compact canonical JSON string."""
        return json.dumps(self.to_canonical_dict(), ensure_ascii=False)


def _extract_json_candidate(raw_text: str) -> str | None:
    """Extract the most likely JSON object substring from raw model text."""
    if not raw_text or not isinstance(raw_text, str):
        return None

    text = raw_text.strip()
    if not text:
        return None

    # 1. Prefer fenced ```json ... ``` or ``` ... ``` blocks.
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()

    # 2. Balanced brace scan starting from first '{'.
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    quote_char = ""
    escaped = False

    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote_char:
                in_string = False
            continue

        if ch in ('"', "'"):
            in_string = True
            quote_char = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]

    return text[start:]


def _repair_json_dict(candidate: str) -> tuple[dict[str, Any] | None, bool]:
    """Parse candidate JSON string, applying safe deterministic repairs if needed."""
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed, False
    except json.JSONDecodeError:
        pass

    # Repair trailing commas before } or ]
    repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        parsed = json.loads(repaired)
        if isinstance(parsed, dict):
            return parsed, True
    except json.JSONDecodeError:
        pass

    # Fallback: Python literal dict (handles single quotes, True/False/None)
    try:
        lit = ast.literal_eval(repaired)
        if isinstance(lit, dict):
            return lit, True
    except (ValueError, SyntaxError):
        pass

    return None, False


def _coerce_legacy_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize minor structural quirks before Pydantic validation."""
    data = dict(payload)

    # Coerce string booleans
    if isinstance(data.get("is_transaction"), str):
        val = data["is_transaction"].strip().lower()
        if val in ("true", "1", "yes"):
            data["is_transaction"] = True
        elif val in ("false", "0", "no"):
            data["is_transaction"] = False

    # If type is ignore, enforce clean ignore fields
    raw_type = str(data.get("type", "")).strip().lower()
    if raw_type == "ignore":
        data["is_transaction"] = False
        data["amount"] = None
        if not data.get("merchant"):
            data["merchant"] = None
        if not data.get("category"):
            data["category"] = None
        if not data.get("payment_mode"):
            data["payment_mode"] = None

    return data


def repair_and_parse_json(raw_text: str) -> tuple[ExpenseExtraction | None, dict[str, Any]]:
    """Parse and validate raw LLM output into ExpenseExtraction with repair diagnostics."""
    candidate = _extract_json_candidate(raw_text)
    if candidate is None:
        return None, {"valid": False, "repaired": False, "error": "no_json_object_found"}

    payload, repaired = _repair_json_dict(candidate)
    if payload is None:
        return None, {"valid": False, "repaired": False, "error": "json_decode_failed"}

    coerced = _coerce_legacy_payload(payload)
    try:
        model = ExpenseExtraction.model_validate(coerced)
        return model, {"valid": True, "repaired": repaired, "error": None}
    except Exception as exc:  # noqa: BLE001
        return None, {"valid": False, "repaired": repaired, "error": str(exc)}


def parse_llm_output(raw_text: str) -> ExpenseExtraction | None:
    """Parse raw LLM output into ExpenseExtraction or return None if invalid."""
    model, _ = repair_and_parse_json(raw_text)
    return model
