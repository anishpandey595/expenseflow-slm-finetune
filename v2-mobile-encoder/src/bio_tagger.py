"""Deterministic multilingual tokenizer and BIO span tagger/decoder."""

from __future__ import annotations

import re
from typing import Any, Optional

# Order matters: VPA handles, formatted numbers, Devanagari (with combining marks),
# Latin alphanumeric words, then single non-whitespace punctuation symbols.
_TOKEN_PATTERN = re.compile(
    r"[A-Za-z0-9._-]+@[A-Za-z0-9.-]+"
    r"|\d+(?:,\d+)*(?:\.\d+)?"
    r"|[\u0900-\u0963\u0966-\u097F]+"
    r"|[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*"
    r"|\S"
)

_AMOUNT_CLEAN_RE = re.compile(
    r"(?:rs\.?|inr|₹)?\s*(\d+(?:,\d+)*(?:\.\d+)?)",
    re.IGNORECASE,
)


def tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    """Tokenize text into ``(token, start_char, end_char)`` tuples deterministically."""
    if not text or not text.strip():
        return []
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN_PATTERN.finditer(text)]


def tokenize_text(text: str) -> list[str]:
    """Tokenize English, Romanized Hinglish, and Hindi Devanagari financial text."""
    return [tok for tok, _, _ in tokenize_with_spans(text)]


def parse_indian_amount(raw: str | None) -> Optional[float]:
    """Parse Indian currency strings like ``Rs. 1,249.50``, ``₹80``, ``INR 500``, ``51.00``."""
    if not raw or not isinstance(raw, str):
        return None
    match = _AMOUNT_CLEAN_RE.search(raw.strip())
    if not match:
        return None
    num_str = match.group(1).replace(",", "")
    try:
        return float(num_str)
    except ValueError:
        return None


def _find_token_subsequence(
    tokens: list[str],
    target_tokens: list[str],
    occupied: list[bool],
    case_insensitive: bool = True,
) -> Optional[tuple[int, int]]:
    """Find the first unoccupied contiguous token slice matching ``target_tokens``."""
    if not target_tokens or len(target_tokens) > len(tokens):
        return None

    norm_target = [t.lower() if case_insensitive else t for t in target_tokens]
    norm_tokens = [t.lower() if case_insensitive else t for t in tokens]

    n = len(norm_target)
    for start in range(len(norm_tokens) - n + 1):
        if any(occupied[start : start + n]):
            continue
        if norm_tokens[start : start + n] == norm_target:
            return start, start + n
    return None


def _tag_span(
    tags: list[str],
    occupied: list[bool],
    start: int,
    end: int,
    entity_type: str,
) -> None:
    """Assign B-/I- tags for ``entity_type`` on ``[start, end)`` and mark occupied."""
    tags[start] = f"B-{entity_type}"
    occupied[start] = True
    for idx in range(start + 1, end):
        tags[idx] = f"I-{entity_type}"
        occupied[idx] = True


def _normalize_numeric_token(tok: str) -> Optional[float]:
    """Return float value if token is a pure number (with optional commas/decimals)."""
    if not re.fullmatch(r"\d+(?:,\d+)*(?:\.\d+)?", tok):
        return None
    try:
        return float(tok.replace(",", ""))
    except ValueError:
        return None


def tag_entities(
    text: str,
    amount: float | str | None = None,
    merchant: Optional[str] = None,
    account: Optional[str] = None,
    is_spam: bool = False,
) -> tuple[list[str], list[str]]:
    """Tokenize ``text`` and produce aligned BIO tags for amount, merchant, and account.

    If ``is_spam`` is True, all BIO tags are forced to ``"O"``.
    """
    tokens = tokenize_text(text)
    tags = ["O"] * len(tokens)
    if is_spam or not tokens:
        return tokens, tags

    occupied = [False] * len(tokens)

    # 1. Tag account first (short exact token like X3266 / XX4821)
    if account:
        acc_tokens = tokenize_text(account)
        span = _find_token_subsequence(tokens, acc_tokens, occupied, case_insensitive=True)
        if span is not None:
            _tag_span(tags, occupied, span[0], span[1], "ACC")

    # 2. Tag merchant (supports multi-word names like "Pankaj Sehgal" / "Swiggy Instamart")
    if merchant:
        merch_tokens = tokenize_text(merchant)
        span = _find_token_subsequence(tokens, merch_tokens, occupied, case_insensitive=True)
        if span is not None:
            _tag_span(tags, occupied, span[0], span[1], "MERCH")

    # 3. Tag amount (exact token sequence or numeric equivalence like 500 vs 500.00)
    if amount is not None:
        amt_str = str(amount).strip() if isinstance(amount, str) else None
        if amt_str:
            amt_tokens = tokenize_text(amt_str)
            span = _find_token_subsequence(tokens, amt_tokens, occupied, case_insensitive=True)
            if span is not None:
                _tag_span(tags, occupied, span[0], span[1], "AMT")
            else:
                target_val = parse_indian_amount(amt_str)
                if target_val is not None:
                    for idx, tok in enumerate(tokens):
                        if occupied[idx]:
                            continue
                        tok_val = _normalize_numeric_token(tok)
                        if tok_val is not None and abs(tok_val - target_val) < 1e-6:
                            _tag_span(tags, occupied, idx, idx + 1, "AMT")
                            break
        else:
            target_val = float(amount)
            for idx, tok in enumerate(tokens):
                if occupied[idx]:
                    continue
                tok_val = _normalize_numeric_token(tok)
                if tok_val is not None and abs(tok_val - target_val) < 1e-6:
                    _tag_span(tags, occupied, idx, idx + 1, "AMT")
                    break

    return tokens, tags


def bio_to_entities(tokens: list[str], bio_tags: list[str]) -> dict[str, Any]:
    """Decode aligned ``tokens`` and ``bio_tags`` into extracted entity values."""
    if len(tokens) != len(bio_tags):
        raise ValueError(
            f"tokens ({len(tokens)}) and bio_tags ({len(bio_tags)}) must have same length"
        )

    spans: dict[str, list[str]] = {"AMT": [], "MERCH": [], "ACC": []}
    current_type: Optional[str] = None
    current_tokens: list[str] = []

    def _flush() -> None:
        nonlocal current_type, current_tokens
        if current_type and current_tokens and not spans[current_type]:
            spans[current_type] = list(current_tokens)
        current_type = None
        current_tokens = []

    for tok, tag in zip(tokens, bio_tags):
        if tag == "O":
            _flush()
            continue
        prefix, ent = tag.split("-", 1)
        if prefix == "B":
            _flush()
            current_type = ent
            current_tokens = [tok]
        elif prefix == "I" and current_type == ent:
            current_tokens.append(tok)
        else:
            _flush()
            current_type = ent
            current_tokens = [tok]
    _flush()

    amt_text = " ".join(spans["AMT"]) if spans["AMT"] else None
    amount_val = parse_indian_amount(amt_text) if amt_text else None
    merchant_val = " ".join(spans["MERCH"]) if spans["MERCH"] else None
    account_val = " ".join(spans["ACC"]) if spans["ACC"] else None

    return {
        "amount": amount_val,
        "amount_text": amt_text,
        "merchant": merchant_val,
        "account": account_val,
    }
