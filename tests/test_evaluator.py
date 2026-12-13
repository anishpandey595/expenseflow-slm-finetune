"""Tests for src/evaluator.py metrics, percentiles, costs, and chart rendering."""

from __future__ import annotations

import pytest

from src.evaluator import (
    compute_percentile,
    estimate_cost_per_10k_usd,
    evaluate_predictions,
    render_benchmark_chart,
)
from src.schema import ExpenseExtraction


@pytest.mark.parametrize(
    ("values", "pct", "expected"),
    [
        ([], 50.0, 0.0),
        ([12.5], 95.0, 12.5),
        ([10.0, 20.0, 30.0, 40.0, 50.0], 50.0, 30.0),
        ([10.0, 20.0, 30.0, 40.0, 50.0], 0.0, 10.0),
        ([10.0, 20.0, 30.0, 40.0, 50.0], 100.0, 50.0),
        ([1.0, 2.0, 3.0, 4.0], 95.0, 3.85),
    ],
)
def test_compute_percentile(values, pct, expected):
    assert compute_percentile(values, pct) == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize(
    ("model_key", "override", "expected_zero"),
    [
        ("regex_baseline", None, True),
        ("finetuned_qwen25_3b_gguf", None, True),
        ("gemini_flash", None, False),
        ("groq_llama", None, False),
        ("gemini_flash", 0.0, True),
    ],
)
def test_estimate_cost_per_10k_usd(model_key, override, expected_zero):
    cost = estimate_cost_per_10k_usd(model_key, override_usd=override)
    if expected_zero:
        assert cost == 0.0
    else:
        assert cost > 0.0


def _sample_eval_records():
    return [
        {
            "id": "e1",
            "raw_input": "Paid Rs. 450 to Zomato",
            "expected": ExpenseExtraction(
                is_transaction=True,
                type="debit",
                amount=450.0,
                currency="INR",
                merchant="Zomato",
                category="Food",
                payment_mode="UPI",
                account_hint="XX1234",
                confidence=0.95,
            ).to_canonical_dict(),
        },
        {
            "id": "e2",
            "raw_input": "482910 is your OTP",
            "expected": ExpenseExtraction(
                is_transaction=False,
                type="ignore",
                amount=None,
                currency="INR",
                merchant=None,
                category=None,
                payment_mode=None,
                account_hint=None,
                confidence=0.98,
            ).to_canonical_dict(),
        },
        {
            "id": "e3",
            "raw_input": "Refund Rs. 1,000.00 from Amazon India",
            "expected": ExpenseExtraction(
                is_transaction=True,
                type="refund",
                amount=1000.0,
                currency="INR",
                merchant="Amazon India",
                category="Refund",
                payment_mode="UPI",
                account_hint="XX4412",
                confidence=0.94,
            ).to_canonical_dict(),
        },
    ]


def test_evaluate_predictions_perfect_score():
    eval_recs = _sample_eval_records()
    preds = [
        {"id": r["id"], "parsed": r["expected"], "latency_ms": 12.0 + i}
        for i, r in enumerate(eval_recs)
    ]
    res = evaluate_predictions(eval_recs, preds, model_name="Perfect SLM", model_key="finetuned_qwen25_3b_gguf")
    assert res["json_validity_rate"] == 1.0
    assert res["exact_match_accuracy"] == 1.0
    assert res["amount_tolerance_accuracy"] == 1.0
    assert res["merchant_f1"] == 1.0
    assert res["category_f1"] == 1.0
    assert res["non_transaction_trap_rejection_rate"] == 1.0
    assert res["estimated_cost_per_10k_usd"] == 0.0


def test_evaluate_predictions_handles_invalid_json_and_missed_trap():
    eval_recs = _sample_eval_records()
    preds = [
        {"id": "e1", "raw_output": "NOT JSON", "latency_ms": 50.0},
        {
            "id": "e2",
            "parsed": ExpenseExtraction(
                is_transaction=True,
                type="debit",
                amount=482910.0,
                merchant="OTP",
                category="Other",
                payment_mode="Unknown",
            ).to_canonical_dict(),
            "latency_ms": 60.0,
        },
        {
            "id": "e3",
            "parsed": ExpenseExtraction(
                is_transaction=True,
                type="refund",
                amount=1004.0,  # within 0.5% tolerance of 1000.0
                merchant="Amazon",
                category="Refund",
                payment_mode="UPI",
            ).to_canonical_dict(),
            "latency_ms": 70.0,
        },
    ]
    res = evaluate_predictions(eval_recs, preds, model_name="Noisy Model")
    assert res["valid_json_count"] == 2
    assert res["json_validity_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert res["non_transaction_trap_rejection_rate"] == 0.0
    assert res["amount_tolerance_accuracy"] == pytest.approx(1 / 3, abs=1e-4)
    assert res["p50_latency_ms"] == 60.0


def test_evaluate_predictions_empty_raises():
    with pytest.raises(ValueError):
        evaluate_predictions([], [], model_name="Empty")


def test_render_benchmark_chart_creates_png(tmp_path):
    results = [
        {
            "model_name": "Regex Baseline",
            "json_validity_rate": 1.0,
            "exact_match_accuracy": 0.15,
            "amount_tolerance_accuracy": 0.85,
            "category_f1": 0.35,
            "non_transaction_trap_rejection_rate": 1.0,
            "p50_latency_ms": 0.1,
            "estimated_cost_per_10k_usd": 0.0,
        },
        {
            "model_name": "Qwen2.5-3B QLoRA",
            "json_validity_rate": 0.99,
            "exact_match_accuracy": 0.94,
            "amount_tolerance_accuracy": 0.98,
            "category_f1": 0.95,
            "non_transaction_trap_rejection_rate": 0.99,
            "p50_latency_ms": 42.0,
            "estimated_cost_per_10k_usd": 0.0,
        },
    ]
    out_png = tmp_path / "chart.png"
    rendered = render_benchmark_chart(results, out_png)
    assert rendered.exists()
    assert rendered.stat().st_size > 10_000
    assert rendered.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
