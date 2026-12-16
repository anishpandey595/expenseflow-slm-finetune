"""Tests for evaluator metrics, edge cases, and Layer-0/1 baseline rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.baseline_rules import predict_sample
from src.evaluator import (
    compute_amount_exact_match,
    compute_macro_f1,
    compute_merchant_f1,
    compute_spam_fpr,
    evaluate_predictions,
    load_jsonl_samples,
    run_baseline_evaluation,
)
from src.schema import LANGUAGES, validate_bio_sequence

V2_DIR = Path(__file__).resolve().parent.parent
EVAL_PATH = V2_DIR / "data" / "eval_hard.jsonl"
METRICS_PATH = V2_DIR / "eval" / "baseline_v2_metrics.json"


@pytest.mark.parametrize(
    ("y_true", "y_pred", "labels", "expected"),
    [
        (["A", "B"], ["A", "B"], ["A", "B"], 1.0),
        (["A", "B"], ["B", "A"], ["A", "B"], 0.0),
        (["A", "A", "B"], ["A", "B", "B"], ["A", "B"], 0.6667),
        ([], [], ["A", "B"], 0.0),
        (["A"], ["A"], [], 0.0),
        (["A", "A"], ["A", "A"], ["A", "B"], 0.5),
    ],
)
def test_compute_macro_f1(y_true, y_pred, labels, expected):
    assert compute_macro_f1(y_true, y_pred, labels) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize(
    ("y_true", "y_pred", "expected"),
    [
        (["SPAM_PROMO_OTP", "SPAM_PROMO_OTP"], ["SPAM_PROMO_OTP", "SPAM_PROMO_OTP"], 0.0),
        (["SPAM_PROMO_OTP", "SPAM_PROMO_OTP"], ["EXPENSE", "SPAM_PROMO_OTP"], 0.5),
        (["SPAM_PROMO_OTP", "SPAM_PROMO_OTP"], ["EXPENSE", "INCOME"], 1.0),
        (["SPAM_PROMO_OTP"], ["BILL_OR_ORDER_ALERT"], 0.0),
        (["EXPENSE", "INCOME"], ["EXPENSE", "INCOME"], 0.0),
        ([], [], 0.0),
    ],
)
def test_compute_spam_fpr(y_true, y_pred, expected):
    assert compute_spam_fpr(y_true, y_pred) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("gold", "pred", "expected"),
    [
        ([51.0, 299.0], [51.0, 299.0], 1.0),
        ([51.0, 299.0], [51.0, None], 0.5),
        ([51.0, 299.0], [52.0, 100.0], 0.0),
        ([None, None], [100.0, None], 0.0),
        ([1249.5], [1249.50001], 1.0),
    ],
)
def test_compute_amount_exact_match(gold, pred, expected):
    assert compute_amount_exact_match(gold, pred) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("gold", "pred", "expected"),
    [
        (["Swiggy", "Zomato"], ["Swiggy", "Zomato"], 1.0),
        (["Swiggy Instamart"], ["  swiggy   instamart "], 1.0),
        (["Swiggy", "Zomato"], ["Swiggy", None], 0.6667),
        ([None, None], ["Swiggy", None], 0.0),
        ([None, None], [None, None], 0.0),
        (["Swiggy"], ["Zepto"], 0.0),
        (["Pankaj Sehgal"], ["Pankaj Sehgal"], 1.0),
    ],
)
def test_compute_merchant_f1(gold, pred, expected):
    assert compute_merchant_f1(gold, pred) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize(
    ("task_type", "text", "expected_label", "expected_amt"),
    [
        (
            "notification",
            "Dear UPI user A/C X3266 debited by 51.00 on date 14Dec26 trf to Pankaj Sehgal Refno 634812345678",
            "EXPENSE",
            51.0,
        ),
        (
            "notification",
            "ICICI Bank Acct XX4821 debited for Rs 450.00 on 15-Dec-26; Zepto Marketplace credited.",
            "EXPENSE",
            450.0,
        ),
        (
            "notification",
            "HDFC A/c XX1092 credited with INR 1500 on 15-Dec-26 from Rohan Ref 634812345679",
            "INCOME",
            1500.0,
        ),
        (
            "notification",
            "When energy dips, munch on this Buy RiteBite Choco Berry Bar (50 gm) @ ₹69",
            "SPAM_PROMO_OTP",
            None,
        ),
        (
            "notification",
            "Congratulations! You are eligible for Snapmint credit limit of Rs 60,000. Apply today!",
            "SPAM_PROMO_OTP",
            None,
        ),
        (
            "notification",
            "Your OTP for Rs. 4,500 transaction at Nykaa is 839201. Do not share.",
            "SPAM_PROMO_OTP",
            None,
        ),
        (
            "notification",
            "Autopay of Rs. 119 for Spotify on HDFC A/c XX1092 failed due to insufficient balance.",
            "BILL_OR_ORDER_ALERT",
            119.0,
        ),
        (
            "notification",
            "Jio Alert: Your plan expires in 2 days. Recharge with Rs. 299 to continue.",
            "BILL_OR_ORDER_ALERT",
            299.0,
        ),
        ("voice", "Spent ₹350 at Haldiram", "EXPENSE", 350.0),
        ("voice", "Rohan ne mujhe 500 bheje", "INCOME", 500.0),
        ("voice", "Maine Rohan ko 500 udhar diye", "LENT", 500.0),
        ("voice", "Maine Meera se 1000 udhar liye", "BORROWED", 1000.0),
        ("voice", "Tarun ne 400 split ke wapas kiye", "SPLIT_RETURN", 400.0),
        ("voice", "Maine 5000 SIP me daale", "SAVINGS", 5000.0),
        ("voice", "मैंने रोहन को ₹500 उधार दिए", "LENT", 500.0),
        ("voice", "मैंने ₹5000 बचत खाते में डाले", "SAVINGS", 5000.0),
        ("voice", "amit se kal 1500 udhar pakda", "BORROWED", 1500.0),
        ("voice", "emergency fund me 2500 side rakhe", "SAVINGS", 2500.0),
    ],
)
def test_baseline_predict_sample_cases(task_type, text, expected_label, expected_amt):
    pred = predict_sample({"task_type": task_type, "text": text})
    assert pred["label"] == expected_label
    validate_bio_sequence(pred["bio_tags"])
    if expected_label == "SPAM_PROMO_OTP":
        assert all(t == "O" for t in pred["bio_tags"])
        assert pred["amount"] is None
    elif expected_amt is not None:
        assert pred["amount"] == pytest.approx(expected_amt)


def test_evaluate_predictions_length_mismatch_raises():
    samples = load_jsonl_samples(EVAL_PATH)[:3]
    with pytest.raises(ValueError):
        evaluate_predictions(samples, [{"label": "EXPENSE"}])


def test_baseline_metrics_json_exists_and_valid():
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert data["total_samples"] == 1000
    assert 0.0 <= data["notification_macro_f1"] <= 1.0
    assert 0.0 <= data["notification_spam_fpr"] <= 1.0
    assert 0.0 <= data["voice_macro_f1"] <= 1.0
    for lang in LANGUAGES:
        assert lang in data["per_language"]


def test_ood_baseline_metrics_within_realistic_bounds():
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert data["notification_macro_f1"] < 0.92
    assert data["notification_spam_fpr"] > 0.02
    assert data["voice_macro_f1"] < 0.93
    assert data["amount_exact_match"] < 0.98
    assert data["per_language"]["hinglish"]["merchant_entity_f1"] > 0.10
    assert data["per_language"]["hi_deva"]["merchant_entity_f1"] > 0.10


def test_run_baseline_evaluation_tmp_output(tmp_path):
    out = tmp_path / "metrics.json"
    res = run_baseline_evaluation(eval_path=EVAL_PATH, out_path=out)
    assert out.exists()
    assert res["total_samples"] == 1000
