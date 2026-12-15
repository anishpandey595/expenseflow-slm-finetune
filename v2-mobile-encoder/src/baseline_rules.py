"""Deterministic Layer-0/1 regex + keyword baseline for v2-mobile-encoder."""

from __future__ import annotations

import re
from typing import Any, Optional

from src.bio_tagger import bio_to_entities, parse_indian_amount, tag_entities, tokenize_text
from src.schema import EdgeTrainingSample

_SPAM_RE = re.compile(
    r"\b(?:otp|one\s*time\s*password|pre-?approved|credit\s*limit|eligible\s*for|snapmint|"
    r"munch\s*on|energy\s*dips|flat\s*\d+%|bit\.ly|kyc\s*is\s*suspended|grab\s*now|"
    r"order\s*now|starting\s*@|dhamaka\s*offer)\b|@\s*₹|ओटीपी|प्री-अप्रूव्ड|बधाई\s*हो",
    re.IGNORECASE,
)

_BILL_RE = re.compile(
    r"\b(?:expires?|autopay\s*.*failed|declined|bill\s*(?:of|generated|due)|"
    r"out\s*for\s*delivery|pay\s*on\s*delivery|recharge\s*with|due\s*on|due\s*hai)\b|"
    r"बिल|देय\s*है|डिलीवरी",
    re.IGNORECASE,
)

_INCOME_RE = re.compile(
    r"\b(?:credited|received|refund|cashback|salary|jama\s*hue|bheje|mile)\b|"
    r"जमा\s*हुए|भेजे|सैलरी",
    re.IGNORECASE,
)

_EXPENSE_RE = re.compile(
    r"\b(?:debited|spent|paid|sent|trf\s*to|order\s*confirmed|payment\s*successful|"
    r"kharch|diye|diya|pay\s*ho\s*gaye)\b|खर्च|दिए|भुगतान|पेमेंट",
    re.IGNORECASE,
)

_SAVINGS_RE = re.compile(r"\b(?:sip|rd|fd|savings|emergency\s*fund|bachat)\b|बचत|एसआईपी", re.IGNORECASE)
_SPLIT_RE = re.compile(r"\b(?:split|returned|wapas|hisab)\b|स्प्लिट|वापस", re.IGNORECASE)
_BORROWED_RE = re.compile(r"\b(?:borrowed|udhar\s*liye|borrow|took\s*.*loan)\b|उधार\s*लिए", re.IGNORECASE)
_LENT_RE = re.compile(r"\b(?:lent|udhar\s*diye|lend|gave\s*.*loan)\b|उधार\s*दिए", re.IGNORECASE)

_ACC_RE = re.compile(r"\b(X{1,2}\d{4})\b")
_AMT_RE = re.compile(
    r"(?:(?:rs\.?|inr|₹)\s*(\d+(?:,\d+)*(?:\.\d+)?))|(?:debited\s+by\s+(\d+(?:\.\d+)?))",
    re.IGNORECASE,
)
_MERCH_TO_RE = re.compile(
    r"(?:\bto\b|\bat\b|\bfrom\b|\bon\b)\s+([A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*)?)"
)


def _extract_amount(text: str) -> Optional[float]:
    m = _AMT_RE.search(text)
    if m:
        raw = m.group(1) or m.group(2)
        return parse_indian_amount(raw)
    # Fallback: first standalone number >= 10
    for num_m in re.finditer(r"\b(\d+(?:,\d+)*(?:\.\d+)?)\b", text):
        val = parse_indian_amount(num_m.group(1))
        if val is not None and val >= 10:
            return val
    return None


def _extract_merchant(text: str) -> Optional[str]:
    m = _MERCH_TO_RE.search(text)
    if m:
        cand = m.group(1).strip()
        if cand.lower() not in {"date", "rs", "inr", "upi", "google", "phonepe"}:
            return cand
    return None


def predict_sample(sample: EdgeTrainingSample | dict[str, Any]) -> dict[str, Any]:
    """Run deterministic Layer-0/1 baseline prediction for a single sample."""
    text = sample.text if isinstance(sample, EdgeTrainingSample) else sample["text"]
    task_type = sample.task_type if isinstance(sample, EdgeTrainingSample) else sample["task_type"]

    if task_type == "notification":
        if _SPAM_RE.search(text):
            label = "SPAM_PROMO_OTP"
        elif _BILL_RE.search(text):
            label = "BILL_OR_ORDER_ALERT"
        elif _INCOME_RE.search(text) and "debited" not in text.lower():
            label = "INCOME"
        elif _EXPENSE_RE.search(text):
            label = "EXPENSE"
        else:
            label = "BILL_OR_ORDER_ALERT"
    else:
        if _SAVINGS_RE.search(text):
            label = "SAVINGS"
        elif _SPLIT_RE.search(text):
            label = "SPLIT_RETURN"
        elif _BORROWED_RE.search(text):
            label = "BORROWED"
        elif _LENT_RE.search(text):
            label = "LENT"
        elif _INCOME_RE.search(text):
            label = "INCOME"
        else:
            label = "EXPENSE"

    is_spam = task_type == "notification" and label == "SPAM_PROMO_OTP"
    if is_spam:
        tokens = tokenize_text(text)
        bio_tags = ["O"] * len(tokens)
        return {
            "label": label,
            "tokens": tokens,
            "bio_tags": bio_tags,
            "amount": None,
            "merchant": None,
            "account": None,
        }

    acc_match = _ACC_RE.search(text)
    account = acc_match.group(1) if acc_match else None
    amount = _extract_amount(text)
    merchant = _extract_merchant(text)

    tokens, bio_tags = tag_entities(
        text,
        amount=amount,
        merchant=merchant,
        account=account,
        is_spam=False,
    )
    decoded = bio_to_entities(tokens, bio_tags)
    return {
        "label": label,
        "tokens": tokens,
        "bio_tags": bio_tags,
        "amount": decoded["amount"],
        "merchant": decoded["merchant"],
        "account": decoded["account"],
    }
