"""Dataset integrity, zero text/template leakage, zero PII, and OOD coverage tests."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.bio_tagger import bio_to_entities
from src.dataset_generator import EVAL_COUNT, EVAL_SEED, _generate_split, normalize_text
from src.evaluator import load_jsonl_samples
from src.schema import LANGUAGES, NOTIFICATION_LABELS, VOICE_LABELS

V2_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = V2_DIR / "data" / "train.jsonl"
EVAL_PATH = V2_DIR / "data" / "eval_hard.jsonl"
CONTRIB_PATH = V2_DIR / "data" / "adversarial_contrib_template.jsonl"

_PHONE_RE = re.compile(r"\b[6-9]\d{9}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_AADHAAR_RE = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")
_SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})"
)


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


def test_zero_template_family_leakage(train_samples, eval_samples):
    train_families = {s.template_family for s in train_samples}
    eval_families = {s.template_family for s in eval_samples}
    assert None not in train_families
    assert None not in eval_families
    assert len(train_families) >= 110
    assert len(eval_families) >= 25
    assert train_families.isdisjoint(eval_families)


def test_train_jsonl_under_25mb():
    assert TRAIN_PATH.stat().st_size < 25 * 1024 * 1024


def test_train_voice_income_has_balanced_support(train_samples):
    voice_inc = [s for s in train_samples if s.task_type == "voice" and s.label == "INCOME"]
    assert len(voice_inc) >= 1200


@pytest.mark.parametrize(
    "verb_cue",
    [
        "paid",
        "spent",
        "ordered",
        "bought",
        "charged",
        "diya",
        "kharch kiye",
        "mangwaya",
        "kat gaye",
        "salary",
        "freelance",
        "stipend",
    ],
)
def test_train_covers_diverse_voice_verbs(train_samples, verb_cue):
    voice_texts = [s.text.lower() for s in train_samples if s.task_type == "voice"]
    assert any(verb_cue in t for t in voice_texts)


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
    assert sum(1 for s in train_samples if s.language == lang) >= 9000
    assert sum(1 for s in eval_samples if s.language == lang) >= 400


def test_task_and_language_ratios_within_target_bounds(train_samples, eval_samples):
    for split, low_n, high_n in ((train_samples, 0.45, 0.55), (eval_samples, 0.58, 0.72)):
        n = len(split)
        notif_ratio = sum(1 for s in split if s.task_type == "notification") / n
        en_ratio = sum(1 for s in split if s.language == "en") / n
        hinglish_ratio = sum(1 for s in split if s.language == "hinglish") / n
        assert low_n <= notif_ratio <= high_n
        assert 0.48 <= en_ratio <= 0.62
        assert 0.38 <= hinglish_ratio <= 0.52
        assert all(s.language in {"en", "hinglish"} for s in split)


def test_spam_samples_all_o_bio_tags_across_both_splits(train_samples, eval_samples):
    for s in train_samples + eval_samples:
        if s.task_type == "notification" and s.label == "SPAM_PROMO_OTP":
            assert all(t == "O" for t in s.bio_tags)
            assert s.amount is None
            assert s.merchant is None


@pytest.mark.parametrize(
    ("trap_type", "expected_label"),
    [
        ("unseen_fintech_phrasing", "EXPENSE"),
        ("abbreviated_typo_debit", "EXPENSE"),
        ("multi_number_bal_first", "EXPENSE"),
        ("multi_number_cashback_first", "EXPENSE"),
        ("ood_bill_or_failed_si", "BILL_OR_ORDER_ALERT"),
        ("disguised_wallet_credit", "SPAM_PROMO_OTP"),
        ("disguised_cart_bait", "SPAM_PROMO_OTP"),
        ("disguised_loan_transfer", "SPAM_PROMO_OTP"),
        ("disguised_fake_late_fee", "SPAM_PROMO_OTP"),
        ("disguised_hinglish_promo", "SPAM_PROMO_OTP"),
    ],
)
def test_eval_hard_contains_required_ood_adversarial_traps(eval_samples, trap_type, expected_label):
    matches = [s for s in eval_samples if s.trap_type == trap_type and s.label == expected_label]
    assert len(matches) >= 1
    if expected_label == "SPAM_PROMO_OTP":
        for m in matches:
            assert all(t == "O" for t in m.bio_tags)


@pytest.mark.parametrize(
    "fintech",
    ["Jupiter", "Slice", "Fi Money", "Federal Bank", "Canara Bank", "IDFC FIRST", "Saraswat Bank"],
)
def test_eval_hard_covers_unseen_fintech_and_regional_banks(eval_samples, fintech):
    assert any(fintech in s.text for s in eval_samples)


@pytest.mark.parametrize("trap_type", ["multi_number_bal_first", "multi_number_cashback_first"])
def test_multi_number_traps_bio_tags_true_amount_only(eval_samples, trap_type):
    rows = [s for s in eval_samples if s.trap_type == trap_type]
    assert len(rows) >= 5
    for r in rows:
        decoded = bio_to_entities(r.tokens, r.bio_tags)
        assert decoded["amount"] == pytest.approx(r.amount)


def test_train_contains_sbi_currencyless_and_icici_traps(train_samples):
    sbi = [s for s in train_samples if s.trap_type == "sbi_currencyless_debit"]
    icici = [s for s in train_samples if s.trap_type == "icici_own_debit_merch_credit"]
    assert len(sbi) >= 100
    assert len(icici) >= 100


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


def test_eval_hard_covers_slang_and_typo_voice_clauses(eval_samples):
    texts = [s.text for s in eval_samples if s.task_type == "voice"]
    assert any("zomto" in t for t in texts)
    assert any("uda diye" in t for t in texts)
    assert any("udhar pakda" in t for t in texts)
    assert "ram ne usko 150 diya" in texts
    assert "kal raat coffee pe 180 uda diye" in texts
    assert "nishtha ne 50 return kiye instamart ke" in texts


def test_eval_hard_generation_is_deterministic():
    regen, _ = _generate_split(EVAL_COUNT, EVAL_SEED, "eval", is_eval=True, forbidden_norm_texts=set())
    disk = load_jsonl_samples(EVAL_PATH)
    assert [s.text for s in regen[:25]] == [s.text for s in disk[:25]]
    assert [s.bio_tags for s in regen[:25]] == [s.bio_tags for s in disk[:25]]
