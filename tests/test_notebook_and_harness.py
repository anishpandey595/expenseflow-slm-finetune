"""Tests for Kaggle T4 notebook structure/syntax and benchmark harness CLI."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from src.benchmark_harness import parse_with_regex_baseline, run_benchmark

NOTEBOOK_PATH = Path("notebooks/train_qwen25_3b_unsloth_t4.ipynb")


def test_notebook_exists_and_valid_nbformat_v4():
    assert NOTEBOOK_PATH.exists()
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 6
    assert nb["metadata"]["kernelspec"]["language"] == "python"


def test_notebook_code_cells_have_valid_python_syntax():
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6

    for idx, cell in enumerate(code_cells):
        lines = [
            line
            for line in cell["source"]
            if not line.lstrip().startswith(("!", "%"))
        ]
        src = "".join(lines)
        if src.strip():
            ast.parse(src, filename=f"notebook_cell_{idx}")


@pytest.mark.parametrize(
    "expected_snippet",
    [
        "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        "r=16",
        "lora_alpha=16",
        "q4_k_m",
        "anish595/expenseflow-qwen2.5-3b-upi-hinglish",
        "HF_TOKEN",
        "eval/finetuned_qwen25_3b_preds.jsonl",
    ],
)
def test_notebook_contains_required_kaggle_config(expected_snippet):
    text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert expected_snippet in text


@pytest.mark.parametrize(
    ("sms_text", "expected_is_txn", "expected_type", "expected_amount"),
    [
        (
            "HDFC Bank: Rs. 1,249.50 debited from A/c XX1042 on 13-12-26 to VPA zomato@okaxis (Zomato). Avl Bal Rs. 14,200.00.",
            True,
            "debit",
            1249.5,
        ),
        (
            "Dear UPI user A/c XX8812 debited by 51.00 on date 13-12-26 trf to Chai Point Refno 123456789012.",
            True,
            "debit",
            51.0,
        ),
        (
            "HDFC Bank: Salary of Rs. 45,000.00 credited to A/c XX1042 on 01-12-26 via NEFT.",
            True,
            "credit",
            45000.0,
        ),
        (
            "Refund of Rs. 649.00 from Amazon India has been credited to ICICI Bank A/c XX4412.",
            True,
            "refund",
            649.0,
        ),
        (
            "482910 is your OTP for HDFC Bank txn of Rs. 2,500.00. Do NOT share.",
            False,
            "ignore",
            None,
        ),
        (
            "Zepto: When energy dips, munch on this! Buy RiteBite Choco Berry Bar (50 gm) @ Rs. 69. Order now!",
            False,
            "ignore",
            None,
        ),
        (
            "Avl Bal in SBI A/c XX8812 as on 13-12-26 is INR 18,450.25.",
            False,
            "ignore",
            None,
        ),
        (
            "HDFC Bank: Transaction of Rs. 1,200.00 at Flipkart FAILED due to incorrect UPI PIN.",
            False,
            "ignore",
            None,
        ),
    ],
)
def test_regex_baseline_parser_cases(sms_text, expected_is_txn, expected_type, expected_amount):
    parsed = parse_with_regex_baseline(sms_text)
    assert parsed.is_transaction is expected_is_txn
    assert parsed.type == expected_type
    assert parsed.amount == expected_amount


def test_run_benchmark_baseline_smoke(tmp_path):
    results_out = tmp_path / "baseline.json"
    chart_out = tmp_path / "chart.png"
    results = run_benchmark(
        eval_path=Path("data/eval.jsonl"),
        results_out=results_out,
        chart_out=chart_out,
        baseline_only=True,
        limit=25,
    )
    assert len(results) == 1
    assert results[0]["total_samples"] == 25
    assert results_out.exists()
    assert chart_out.exists()


def test_run_benchmark_with_finetuned_preds_file(tmp_path):
    eval_lines = Path("data/eval.jsonl").read_text(encoding="utf-8").splitlines()[:10]
    ft_preds_path = tmp_path / "ft_preds.jsonl"
    with ft_preds_path.open("w", encoding="utf-8") as fh:
        for line in eval_lines:
            row = json.loads(line)
            fh.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "raw_output": json.dumps(row["expected"]),
                        "latency_ms": 38.5,
                    }
                )
                + "\n"
            )

    results = run_benchmark(
        eval_path=Path("data/eval.jsonl"),
        results_out=tmp_path / "bench.json",
        chart_out=tmp_path / "bench.png",
        baseline_only=False,
        finetuned_preds_path=ft_preds_path,
        limit=10,
    )
    assert len(results) == 2
    assert results[1]["model_name"] == "Qwen2.5-3B QLoRA (GGUF)"
    assert results[1]["exact_match_accuracy"] == 1.0


@pytest.mark.parametrize(
    ("sms_text", "expected_mode", "expected_acct"),
    [
        ("INR 1,999.00 spent on ICICI Bank Card XX3104 at Amazon India on 13-12-26.", "Card", "XX3104"),
        ("Sent Rs.500.00 from Kotak Bank A/c XX5190 to Jio Fiber via NetBanking.", "NetBanking", "XX5190"),
        ("Paytm Wallet: Cashback/Refund of ₹120.00 received from Zomato.", "Wallet", None),
        ("Paid ₹240 to Blinkit (blinkit@okaxis) using GPay from Axis Bank XX6734.", "UPI", "XX6734"),
        ("A/c XX1042 debited by 85.00 trf to Local Kirana", "UPI", "XX1042"),
        ("HDFC Bank: Your A/c XX1042 is debited for Rs.", "Unknown", None),
    ],
)
def test_regex_baseline_payment_mode_and_account_hint(sms_text, expected_mode, expected_acct):
    parsed = parse_with_regex_baseline(sms_text)
    if parsed.is_transaction:
        assert parsed.payment_mode == expected_mode
        assert parsed.account_hint == expected_acct
    else:
        assert parsed.type == "ignore"


def test_run_benchmark_with_mocked_gemini_and_groq(tmp_path, monkeypatch):
    class _FakeResponse:
        def __init__(self, payload: dict):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            sample_json = json.dumps(
                {
                    "is_transaction": True,
                    "type": "debit",
                    "amount": 100.0,
                    "currency": "INR",
                    "merchant": "Zomato",
                    "category": "Food",
                    "payment_mode": "UPI",
                    "account_hint": "XX1042",
                    "confidence": 0.95,
                }
            )
            if "generativelanguage" in url:
                return _FakeResponse({"candidates": [{"content": {"parts": [{"text": sample_json}]}}]})
            return _FakeResponse({"choices": [{"message": {"content": sample_json}}]})

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setattr("src.benchmark_harness.httpx.Client", _FakeClient)

    results = run_benchmark(
        eval_path=Path("data/eval.jsonl"),
        results_out=tmp_path / "all_models.json",
        chart_out=tmp_path / "all_models.png",
        baseline_only=False,
        with_gemini=True,
        with_groq=True,
        limit=4,
    )
    names = [r["model_name"] for r in results]
    assert "Regex Baseline" in names
    assert "Gemini Flash (BYOK)" in names
    assert "Groq Llama 8B (BYOK)" in names


def test_run_benchmark_missing_api_keys_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        run_benchmark(
            eval_path=Path("data/eval.jsonl"),
            results_out=tmp_path / "g.json",
            chart_out=tmp_path / "g.png",
            baseline_only=False,
            with_gemini=True,
            limit=2,
        )

    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        run_benchmark(
            eval_path=Path("data/eval.jsonl"),
            results_out=tmp_path / "q.json",
            chart_out=tmp_path / "q.png",
            baseline_only=False,
            with_groq=True,
            limit=2,
        )

