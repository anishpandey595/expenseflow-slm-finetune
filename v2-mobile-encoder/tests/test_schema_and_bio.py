"""Exhaustive tests for schema validation, BIO transitions, tokenization, and round-trips."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.bio_tagger import (
    bio_to_entities,
    parse_indian_amount,
    tag_entities,
    tokenize_text,
    tokenize_with_spans,
)
from src.schema import (
    BIO_TAGS,
    CHANNELS,
    EdgeTrainingSample,
    LANGUAGES,
    NOTIFICATION_LABELS,
    TASK_TYPES,
    VOICE_LABELS,
    validate_bio_sequence,
)


def _make_sample(**overrides):
    base = {
        "id": "test_001",
        "task_type": "notification",
        "language": "en",
        "channel": "bank_sms",
        "text": "Paid Rs. 250 to Swiggy from X3266",
        "label": "EXPENSE",
        "tokens": ["Paid", "Rs", ".", "250", "to", "Swiggy", "from", "X3266"],
        "bio_tags": ["O", "O", "O", "B-AMT", "O", "B-MERCH", "O", "B-ACC"],
        "amount": 250.0,
        "merchant": "Swiggy",
        "account": "X3266",
    }
    base.update(overrides)
    return EdgeTrainingSample(**base)


def test_constants_defined():
    assert TASK_TYPES == ["notification", "voice"]
    assert len(NOTIFICATION_LABELS) == 4
    assert len(VOICE_LABELS) == 6
    assert len(BIO_TAGS) == 7
    assert LANGUAGES == ["en", "hinglish", "hi_deva"]
    assert len(CHANNELS) == 6


@pytest.mark.parametrize("label", NOTIFICATION_LABELS)
def test_valid_notification_labels(label):
    if label == "SPAM_PROMO_OTP":
        s = _make_sample(
            label=label,
            channel="promo_spam",
            bio_tags=["O"] * 8,
            amount=None,
            merchant=None,
            account=None,
        )
    else:
        s = _make_sample(label=label)
    assert s.label == label


@pytest.mark.parametrize("label", VOICE_LABELS)
def test_valid_voice_labels(label):
    s = _make_sample(
        task_type="voice",
        channel="voice_clause",
        label=label,
    )
    assert s.label == label


@pytest.mark.parametrize("bad_label", ["LENT", "BORROWED", "SAVINGS", "SPLIT_RETURN"])
def test_notification_rejects_voice_only_labels(bad_label):
    with pytest.raises(ValidationError):
        _make_sample(task_type="notification", label=bad_label)


@pytest.mark.parametrize("bad_label", ["SPAM_PROMO_OTP", "BILL_OR_ORDER_ALERT"])
def test_voice_rejects_notification_only_labels(bad_label):
    with pytest.raises(ValidationError):
        _make_sample(task_type="voice", channel="voice_clause", label=bad_label)


@pytest.mark.parametrize(
    "bad_bio",
    [
        ["I-AMT", "O", "O", "O", "O", "O", "O", "O"],
        ["I-MERCH", "O", "O", "O", "O", "O", "O", "O"],
        ["I-ACC", "O", "O", "O", "O", "O", "O", "O"],
        ["O", "I-AMT", "O", "O", "O", "O", "O", "O"],
        ["O", "O", "I-MERCH", "O", "O", "O", "O", "O"],
        ["O", "O", "O", "B-AMT", "I-MERCH", "O", "O", "O"],
        ["O", "O", "O", "B-MERCH", "I-AMT", "O", "O", "O"],
        ["O", "O", "O", "B-ACC", "I-MERCH", "O", "O", "O"],
        ["O", "O", "O", "B-AMT", "I-ACC", "O", "O", "O"],
        ["O", "B-AMT", "I-AMT", "I-MERCH", "O", "O", "O", "O"],
    ],
)
def test_invalid_bio_transitions_rejected(bad_bio):
    with pytest.raises(ValidationError):
        _make_sample(bio_tags=bad_bio)


@pytest.mark.parametrize(
    "good_bio",
    [
        ["O", "O", "O", "B-AMT", "O", "B-MERCH", "O", "B-ACC"],
        ["O", "O", "B-AMT", "I-AMT", "O", "B-MERCH", "I-MERCH", "O"],
        ["B-MERCH", "I-MERCH", "I-MERCH", "O", "O", "O", "O", "O"],
        ["O", "O", "O", "O", "O", "O", "O", "O"],
        ["B-ACC", "I-ACC", "O", "B-AMT", "O", "O", "O", "O"],
        ["O", "B-AMT", "O", "B-MERCH", "I-MERCH", "O", "B-ACC", "O"],
    ],
)
def test_valid_bio_transitions_accepted(good_bio):
    validate_bio_sequence(good_bio)
    s = _make_sample(bio_tags=good_bio)
    assert s.bio_tags == good_bio


@pytest.mark.parametrize(
    "spam_bio",
    [
        ["O", "O", "O", "B-AMT", "O", "O", "O", "O"],
        ["O", "O", "O", "O", "O", "B-MERCH", "O", "O"],
        ["O", "O", "O", "O", "O", "O", "O", "B-ACC"],
        ["B-AMT", "I-AMT", "O", "O", "O", "O", "O", "O"],
        ["O", "B-MERCH", "I-MERCH", "O", "O", "O", "O", "O"],
    ],
)
def test_spam_promo_otp_must_have_all_o_bio_tags(spam_bio):
    with pytest.raises(ValidationError, match="SPAM_PROMO_OTP"):
        _make_sample(
            label="SPAM_PROMO_OTP",
            channel="promo_spam",
            bio_tags=spam_bio,
        )


def test_length_mismatch_rejected():
    with pytest.raises(ValidationError, match="Length mismatch"):
        _make_sample(bio_tags=["O", "O"])


def test_empty_token_rejected():
    with pytest.raises(ValidationError):
        _make_sample(
            tokens=["Paid", " ", "250", "to", "Swiggy", "from", "X3266", "now"],
        )


def test_negative_amount_rejected():
    with pytest.raises(ValidationError):
        _make_sample(amount=-10.0)


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        _make_sample(unexpected_field="boom")


def test_empty_bio_sequence_raises():
    with pytest.raises(ValueError):
        validate_bio_sequence([])


def test_unknown_bio_tag_raises():
    with pytest.raises(ValueError):
        validate_bio_sequence(["B-FOO"])


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Rs. 1,249.50", 1249.5),
        ("₹80", 80.0),
        ("INR 500", 500.0),
        ("51.00", 51.0),
        ("Rs.299", 299.0),
        ("1,00,000.25", 100000.25),
        ("₹ 1,500", 1500.0),
        ("rs 45.75", 45.75),
        ("0.50", 0.5),
        ("60,000", 60000.0),
        ("", None),
        ("   ", None),
        ("no number here", None),
        (None, None),
    ],
)
def test_parse_indian_amount(raw, expected):
    res = parse_indian_amount(raw)
    if expected is None:
        assert res is None
    else:
        assert res == pytest.approx(expected)


@pytest.mark.parametrize(
    ("text", "expected_subtokens"),
    [
        ("Rs. 1,249.50 spent", ["Rs", ".", "1,249.50", "spent"]),
        ("Paid ₹80 to Chai", ["Paid", "₹", "80", "to", "Chai"]),
        ("debited by 51.00", ["debited", "by", "51.00"]),
        ("rahul@okicici paid", ["rahul@okicici", "paid"]),
        ("मैंने किराना स्टोर पर ₹250 दिए।", ["मैंने", "किराना", "स्टोर", "पर", "₹", "250", "दिए", "।"]),
        ("Swiggy Instamart order", ["Swiggy", "Instamart", "order"]),
    ],
)
def test_tokenize_text_preserves_multilingual_tokens(text, expected_subtokens):
    tokens = tokenize_text(text)
    assert tokens == expected_subtokens


def test_tokenize_with_spans_offsets_match_text():
    text = "Dear UPI user A/C X3266 debited by 51.00 trf to Pankaj Sehgal"
    spans = tokenize_with_spans(text)
    for tok, start, end in spans:
        assert text[start:end] == tok


@pytest.mark.parametrize(
    ("text", "amount", "merchant", "account"),
    [
        (
            "Dear UPI user A/C X3266 debited by 51.00 on date 14Dec26 trf to Pankaj Sehgal Refno 634812345678",
            "51.00",
            "Pankaj Sehgal",
            "X3266",
        ),
        (
            "ICICI Bank Acct XX4821 debited for Rs 1,249.50 on 15-Dec-26; Swiggy Instamart credited.",
            "1,249.50",
            "Swiggy Instamart",
            "XX4821",
        ),
        (
            "मैंने किराना स्टोर पर ₹250 दिए।",
            250.0,
            "किराना स्टोर",
            None,
        ),
        (
            "गूगल पे से रमेश किराना को ₹1,500 का भुगतान सफल रहा।",
            "1,500",
            "रमेश किराना",
            None,
        ),
        (
            "Paid INR 500 to Third Wave Coffee from X9914",
            500.0,
            "Third Wave Coffee",
            "X9914",
        ),
    ],
)
def test_bio_tag_and_decode_roundtrip(text, amount, merchant, account):
    tokens, tags = tag_entities(text, amount=amount, merchant=merchant, account=account)
    validate_bio_sequence(tags)
    decoded = bio_to_entities(tokens, tags)
    expected_amt = parse_indian_amount(str(amount)) if isinstance(amount, str) else amount
    assert decoded["amount"] == pytest.approx(expected_amt)
    assert decoded["merchant"] == merchant
    assert decoded["account"] == account


@pytest.mark.parametrize("fuzz_text", ["", "   ", "!!!", "???", "₹", "..."])
def test_tokenizer_and_tagger_handle_fuzz_inputs(fuzz_text):
    tokens, tags = tag_entities(fuzz_text, amount=100.0, merchant="Test")
    assert len(tokens) == len(tags)
    assert all(t == "O" for t in tags)


def test_tag_entities_spam_forces_all_o():
    tokens, tags = tag_entities(
        "Your OTP for Rs. 4,500 at Swiggy is 839201",
        amount=4500.0,
        merchant="Swiggy",
        is_spam=True,
    )
    assert len(tokens) > 0
    assert all(t == "O" for t in tags)


def test_bio_to_entities_length_mismatch_raises():
    with pytest.raises(ValueError):
        bio_to_entities(["a", "b"], ["O"])
