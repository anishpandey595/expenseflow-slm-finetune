"""Strict Pydantic v2 schema and BIO tag invariants for v2-mobile-encoder."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

TASK_TYPES: list[str] = ["notification", "voice"]
NOTIFICATION_LABELS: list[str] = [
    "EXPENSE",
    "INCOME",
    "BILL_OR_ORDER_ALERT",
    "SPAM_PROMO_OTP",
]
VOICE_LABELS: list[str] = [
    "EXPENSE",
    "INCOME",
    "LENT",
    "BORROWED",
    "SPLIT_RETURN",
    "SAVINGS",
]
BIO_TAGS: list[str] = [
    "O",
    "B-AMT",
    "I-AMT",
    "B-MERCH",
    "I-MERCH",
    "B-ACC",
    "I-ACC",
]
LANGUAGES: list[str] = ["en", "hinglish", "hi_deva"]
CHANNELS: list[str] = [
    "bank_sms",
    "upi_push",
    "commerce_push",
    "bill_alert",
    "promo_spam",
    "voice_clause",
]

TaskType = Literal["notification", "voice"]
LanguageType = Literal["en", "hinglish", "hi_deva"]
ChannelType = Literal[
    "bank_sms",
    "upi_push",
    "commerce_push",
    "bill_alert",
    "promo_spam",
    "voice_clause",
]
BioTagType = Literal[
    "O",
    "B-AMT",
    "I-AMT",
    "B-MERCH",
    "I-MERCH",
    "B-ACC",
    "I-ACC",
]

_VALID_LABEL_MAP: dict[str, set[str]] = {
    "notification": set(NOTIFICATION_LABELS),
    "voice": set(VOICE_LABELS),
}


def validate_bio_sequence(bio_tags: list[str]) -> None:
    """Validate that a BIO tag sequence is non-empty and follows valid BIO transitions.

    An ``I-X`` tag may only follow ``B-X`` or ``I-X`` of the same entity type ``X``.
    """
    if not bio_tags:
        raise ValueError("bio_tags must not be empty")

    prev_entity: Optional[str] = None
    for idx, tag in enumerate(bio_tags):
        if tag not in BIO_TAGS:
            raise ValueError(f"Invalid BIO tag {tag!r} at index {idx}")
        if tag == "O":
            prev_entity = None
            continue
        prefix, entity = tag.split("-", 1)
        if prefix == "B":
            prev_entity = entity
        elif prefix == "I":
            if prev_entity != entity:
                raise ValueError(
                    f"Invalid BIO transition at index {idx}: {tag!r} cannot follow "
                    f"{bio_tags[idx - 1]!r}" if idx > 0 else
                    f"Invalid BIO transition at index 0: sequence cannot start with {tag!r}"
                )
            prev_entity = entity


class EdgeTrainingSample(BaseModel):
    """Validated training/evaluation sample for the Dual-Head + BIO encoder."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(..., min_length=1)
    task_type: TaskType
    language: LanguageType
    channel: ChannelType
    text: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)
    tokens: list[str] = Field(..., min_length=1)
    bio_tags: list[BioTagType] = Field(..., min_length=1)
    amount: Optional[float] = Field(default=None, ge=0.0)
    merchant: Optional[str] = None
    account: Optional[str] = None
    is_adversarial: bool = False
    trap_type: Optional[str] = None
    template_family: Optional[str] = None

    @model_validator(mode="after")
    def _validate_invariants(self) -> "EdgeTrainingSample":
        allowed_labels = _VALID_LABEL_MAP[self.task_type]
        if self.label not in allowed_labels:
            raise ValueError(
                f"Invalid label {self.label!r} for task_type={self.task_type!r}; "
                f"expected one of {sorted(allowed_labels)}"
            )

        if len(self.tokens) != len(self.bio_tags):
            raise ValueError(
                f"Length mismatch: len(tokens)={len(self.tokens)} != "
                f"len(bio_tags)={len(self.bio_tags)}"
            )

        for idx, tok in enumerate(self.tokens):
            if not tok or not tok.strip():
                raise ValueError(f"Token at index {idx} must be non-empty")

        validate_bio_sequence(list(self.bio_tags))

        # Safety invariant: SPAM_PROMO_OTP must never emit any entity tags.
        if self.task_type == "notification" and self.label == "SPAM_PROMO_OTP":
            if any(tag != "O" for tag in self.bio_tags):
                raise ValueError(
                    "Safety invariant violated: SPAM_PROMO_OTP samples must have 100% 'O' BIO tags"
                )

        return self
