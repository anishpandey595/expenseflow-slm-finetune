"""Deterministic Layer-0/1 regex + keyword baseline for v2-mobile-encoder."""

from __future__ import annotations

import re
from typing import Any, Optional

from src.bio_tagger import bio_to_entities, parse_indian_amount, tag_entities, tokenize_text
from src.schema import EdgeTrainingSample

_SPAM_RE = re.compile(
    r"\b(?:otp|one\s*time\s*password|pre-?approved|credit\s*limit|eligible\s*for|snapmint|"
    r"munch\s*on|energy\s*dips|flat\s*\d+%|bit\.ly|kyc\s*is\s*suspended|grab\s*now|"
    r"order\s*now|starting\s*@|dhamaka\s*offer|promo\s*wallet|rewards\s*link)\b|@\s*₹|ओटीपी|प्री-अप्रूव्ड",
    re.IGNORECASE,
)

_BILL_RE = re.compile(
    r"\b(?:expires?|autopay\s*.*failed|auto-?debit.*ruk|standing\s*instruction|declined|"
    r"bill\s*(?:of|generated|due)|statement\s*total|out\s*for\s*delivery|pay\s*on\s*delivery|"
    r"recharge\s*with|due\s*on|due\s*hai|renewal)\b|"
    r"बिल|देय\s*है|डिलीवरी|ऑटो-पेमेंट.*रुक",
    re.IGNORECASE,
)

_INCOME_RE = re.compile(
    r"\b(?:credited|received|refund|cashback|salary|jama\s*hue|bheje|mile|incoming|daal\s*diye|aaye)\b|"
    r"जमा\s*हुए|भेजे|सैलरी|आए",
    re.IGNORECASE,
)

_EXPENSE_RE = re.compile(
    r"\b(?:debited|debtd|spent|paid|sent|trf\s*to|order\s*confirmed|payment\s*successful|"
    r"kharch|diye|diya|pay\s*ho\s*gaye|kat\s*gaye|uda\s*diye|mangwaya|blew|grabbed)\b|"
    r"खर्च|दिए|भुगतान|पेमेंट|कटे|कटने|थमाए|भेज\s*दिए",
    re.IGNORECASE,
)

_SAVINGS_RE = re.compile(
    r"\b(?:sip|rd|fd|savings|emergency\s*fund|bachat|side\s*rakhe|stashed)\b|बचत|एसआईपी|आपातकालीन\s*फंड",
    re.IGNORECASE,
)
_SPLIT_RE = re.compile(
    r"\b(?:split|returned|wapas|hisab|settled)\b|स्प्लिट|वापस|लौटाए",
    re.IGNORECASE,
)
_BORROWED_RE = re.compile(
    r"\b(?:borrowed|udhar\s*(?:liye|pakda)|borrow|took\s*.*loan)\b|उधार\s*(?:लिए|पकड़े)",
    re.IGNORECASE,
)
_LENT_RE = re.compile(
    r"\b(?:lent|udhar\s*diye|lend|gave\s*.*loan|spotted)\b|उधार\s*दिए",
    re.IGNORECASE,
)

_ACC_RE = re.compile(r"\b(X{1,2}\d{4})\b")
_AMT_RE = re.compile(
    r"(?:(?:rs\.?|inr|₹)\s*(\d+(?:,\d+)*(?:\.\d+)?))|(?:debited\s+by\s+(\d+(?:\.\d+)?))",
    re.IGNORECASE,
)
_MERCH_TO_RE = re.compile(
    r"(?:\bto\b|\bat\b|\bfrom\b|\bon\b|@)\s+([A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*)?)"
)
_HINGLISH_MERCH_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9]*(?:\s+[A-Za-z][A-Za-z0-9]*)?)\s+(?:ko|se|par|pe|ke\s+liye|ne)\b",
    re.IGNORECASE,
)
_HI_MERCH_RE = re.compile(
    r"([\u0900-\u0963\u0966-\u097F]+(?:\s+[\u0900-\u0963\u0966-\u097F]+)?)\s+(?:को|से|पर|ने|के)\b"
)

_STOP_MERCH = {
    "date", "rs", "inr", "upi", "google", "phonepe", "maine", "aapke", "aapka",
    "मैंने", "आपके", "आपका", "कल", "आज", "रात", "भाई", "रुपये",
}


def _extract_amount(text: str) -> Optional[float]:
    m = _AMT_RE.search(text)
    if m:
        raw = m.group(1) or m.group(2)
        return parse_indian_amount(raw)
    for num_m in re.finditer(r"\b(\d+(?:,\d+)*(?:\.\d+)?)\b", text):
        val = parse_indian_amount(num_m.group(1))
        if val is not None and val >= 10:
            return val
    return None


def _extract_merchant(text: str) -> Optional[str]:
    for rx in (_MERCH_TO_RE, _HINGLISH_MERCH_RE, _HI_MERCH_RE):
        m = rx.search(text)
        if m:
            cand = m.group(1).strip()
            if cand.lower() not in _STOP_MERCH and len(cand) >= 2:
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
