"""Dataset integrity, zero leakage, zero PII, and adversarial coverage tests."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from src.dataset_generator import _generate_split, EVAL_COUNT, EVAL_SEED, normalize_text
from src.evaluator import load_jsonl_samples
from src.schema import LANGUAGES, NOTIFICATION_LABELS, VOICE_LABELS

V2_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = V2_DIR / "data" / "train.jsonl"
EVAL_PATH = V2_DIR / "data" / "eval_hard.jsonl"
CONTRIB_PATH = V2_DIR / "data" / "adversarial_contrib_template.jsonl"

_PHONE_RE = re.compile(r"\b[6-9]\d{9}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_AADHAAR_RE = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")
_SECRET_RE = re.compile(r"(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})")


@pytest.fixture(scope="module")
def train_samples():
    return load_jsonl_samples(TRAIN_PATH)


@pytest.fixture(scope="module")
def eval_samples():
    return load_jsonl_samples(EVAL_PATH)


@pytest.fixture(scope="module")
def contrib_samples():
    return load_jsonl_samples(CONTRIB_PATH)


def test_exact_split_counts(train_samples, eval_samples, contrib_samples):
    assert len(train_samples) == 25_000
    assert len(eval_samples) == 1_000
    assert len(contrib_samples) == 10


def test_zero_exact_and_normalized_train_eval_overlap(train_samples, eval_samples):
    train_raw = {s.text for s in train_samples}
    eval_raw = {s.text for s in eval_samples}
    assert len(train_raw & eval_raw) == 0

    train_norm = {normalize_text(s.text) for s in train_samples}
    eval_norm = {normalize_text(s.text) for s in eval_samples}
    assert len(train_norm & eval_norm) == 0


@pytest.mark.parametrize(
    ("pattern_name", "pattern"),
    [
        ("indian_mobile_10digit", _PHONE_RE),
        ("pan_card", _PAN_RE),
        ("aadhaar_12digit", _AADHAAR_RE),
        ("api_secret", _SECRET_RE),
    ],
)
def test_zero_real_pii_or_secrets_in_datasets(train_samples, eval_samples, pattern_name, pattern):
    for s in train_samples + eval_samples:
        assert not pattern.search(s.text), f"{pattern_name} hit in {s.id}: {s.text}"


@pytest.mark.parametrize("label", NOTIFICATION_LABELS)
def test_train_covers_all_notification_labels(train_samples, label):
    count = sum(1 for s in train_samples if s.task_type == "notification" and s.label == label)
    assert count >= 1000


@pytest.mark.parametrize("label", NOTIFICATION_LABELS)
def test_eval_covers_all_notification_labels(eval_samples, label):
    count = sum(1 for s in eval_samples if s.task_type == "notification" and s.label == label)
    assert count >= 50


@pytest.mark.parametrize("label", VOICE_LABELS)
def test_train_covers_all_voice_labels(train_samples, label):
    count = sum(1 for s in train_samples if s.task_type == "voice" and s.label == label)
    assert count >= 500


@pytest.mark.parametrize("label", VOICE_LABELS)
def test_eval_covers_all_voice_labels(eval_samples, label):
    count = sum(1 for s in eval_samples if s.task_type == "voice" and s.label == label)
    assert count >= 25


@pytest.mark.parametrize("lang", LANGUAGES)
def test_train_and_eval_cover_all_languages(train_samples, eval_samples, lang):
    assert sum(1 for s in train_samples if s.language == lang) >= 4000
    assert sum(1 for s in eval_samples if s.language == lang) >= 150


def test_task_and_language_ratios_within_target_bounds(train_samples, eval_samples):
    for split in (train_samples, eval_samples):
        n = len(split)
        notif_ratio = sum(1 for s in split if s.task_type == "notification") / n
        en_ratio = sum(1 for s in split if s.language == "en") / n
        hi_ratio = sum(1 for s in split if s.language == "hi_deva") / n
        assert 0.58 <= notif_ratio <= 0.72
        assert 0.38 <= en_ratio <= 0.52
        assert 0.15 <= hi_ratio <= 0.25


def test_spam_samples_all_o_bio_tags_across_both_splits(train_samples, eval_samples):
    for s in train_samples + eval_samples:
        if s.task_type == "notification" and s.label == "SPAM_PROMO_OTP":
            assert all(t == "O" for t in s.bio_tags)
            assert s.amount is None
            assert s.merchant is None


@pytest.mark.parametrize(
    ("trap_type", "expected_label"),
    [
        ("sbi_currencyless_debit", "EXPENSE"),
        ("icici_own_debit_merch_credit", "EXPENSE"),
        ("catalog_price_tag_promo", "SPAM_PROMO_OTP"),
        ("credit_eligibility_trap", "SPAM_PROMO_OTP"),
        ("otp_with_amount", "SPAM_PROMO_OTP"),
        ("phishing_spoof", "SPAM_PROMO_OTP"),
        ("expiry_alert", "BILL_OR_ORDER_ALERT"),
        ("failed_autopay", "BILL_OR_ORDER_ALERT"),
    ],
)
def test_eval_hard_contains_required_adversarial_traps(eval_samples, trap_type, expected_label):
    matches = [s for s in eval_samples if s.trap_type == trap_type and s.label == expected_label]
    assert len(matches) >= 1


def test_dual_head_same_phrase_disambiguation_in_eval_hard(eval_samples):
    notif_jio = [
        s for s in eval_samples
        if s.task_type == "notification" and s.text == "Jio recharge 299"
    ]
    voice_jio = [
        s for s in eval_samples
        if s.task_type == "voice" and s.text == "Jio recharge 299"
    ]
    assert len(notif_jio) >= 1 and notif_jio[0].label == "BILL_OR_ORDER_ALERT"
    assert len(voice_jio) >= 1 and voice_jio[0].label == "EXPENSE"


def test_eval_hard_sbi_currencyless_exact_entity_extraction(eval_samples):
    sbi = next(s for s in eval_samples if s.trap_type == "sbi_currencyless_debit" and s.amount == 51.0)
    assert sbi.merchant == "Pankaj Sehgal"
    assert sbi.account == "X3266"


def test_eval_hard_generation_is_deterministic():
    regen, _ = _generate_split(EVAL_COUNT, EVAL_SEED, "eval", is_eval=True, forbidden_norm_texts=set())
    disk = load_jsonl_samples(EVAL_PATH)
    assert [s.text for s in regen[:25]] == [s.text for s in disk[:25]]
    assert [s.bio_tags for s in regen[:25]] == [s.bio_tags for s in disk[:25]]
