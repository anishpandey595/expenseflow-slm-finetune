"""Dataset quality, leakage, PII-safety, and coverage tests."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from src.dataset_generator import (
    DEFAULT_EVAL_COUNT,
    DEFAULT_TRAIN_COUNT,
    PII_AADHAAR_RE,
    PII_PAN_RE,
    PII_PHONE_RE,
    generate_datasets,
)
from src.evaluator import load_jsonl
from src.schema import ExpenseExtraction

DATA_DIR = Path("data")
TRAIN_PATH = DATA_DIR / "train.jsonl"
EVAL_PATH = DATA_DIR / "eval.jsonl"


@pytest.fixture(scope="module")
def train_rows() -> list[dict]:
    assert TRAIN_PATH.exists(), "data/train.jsonl must exist"
    return load_jsonl(TRAIN_PATH)


@pytest.fixture(scope="module")
def eval_rows() -> list[dict]:
    assert EVAL_PATH.exists(), "data/eval.jsonl must exist"
    return load_jsonl(EVAL_PATH)


def test_dataset_exact_counts(train_rows, eval_rows):
    assert len(train_rows) == DEFAULT_TRAIN_COUNT
    assert len(eval_rows) == DEFAULT_EVAL_COUNT


def test_zero_train_eval_leakage(train_rows, eval_rows):
    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower())

    train_inputs = {norm(r["raw_input"]) for r in train_rows}
    eval_inputs = {norm(r["raw_input"]) for r in eval_rows}

    assert len(train_inputs) == len(train_rows), "Duplicate inputs inside train.jsonl"
    assert len(eval_inputs) == len(eval_rows), "Duplicate inputs inside eval.jsonl"
    assert train_inputs.isdisjoint(eval_inputs), "Train/eval exact input leakage detected!"


def test_zero_pii_across_all_records(train_rows, eval_rows):
    for row in train_rows + eval_rows:
        text = row["raw_input"]
        assert not PII_PHONE_RE.search(text), f"10-digit phone pattern in {row['id']}: {text}"
        assert not PII_PAN_RE.search(text), f"PAN pattern in {row['id']}: {text}"
        assert not PII_AADHAAR_RE.search(text), f"Aadhaar pattern in {row['id']}: {text}"


def test_chatml_messages_and_pydantic_validity(train_rows, eval_rows):
    for row in train_rows + eval_rows:
        msgs = row["messages"]
        assert len(msgs) == 3
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        assert msgs[1]["content"] == row["raw_input"]

        expected_obj = ExpenseExtraction.model_validate(row["expected"])
        assistant_obj = ExpenseExtraction.model_validate(json.loads(msgs[2]["content"]))
        assert expected_obj == assistant_obj


@pytest.mark.parametrize(
    "required_domain",
    [
        "bank_upi_debit",
        "bank_salary_credit",
        "bank_p2p_credit",
        "refund",
        "hinglish_voice",
        "trap_otp",
        "trap_promo_catalog",
        "trap_promo_offer",
        "trap_balance_alert",
        "trap_failed_txn",
    ],
)
def test_train_domain_coverage(train_rows, required_domain):
    counts = Counter(r["domain"] for r in train_rows)
    assert counts[required_domain] >= 10, f"Low coverage for {required_domain}: {counts[required_domain]}"


@pytest.mark.parametrize(
    "required_eval_domain",
    [
        "bank_upi_debit",
        "refund",
        "hinglish_voice",
        "malformed_truncated_debit",
    ],
)
def test_eval_hard_edge_coverage(eval_rows, required_eval_domain):
    counts = Counter(r["domain"] for r in eval_rows)
    assert counts[required_eval_domain] >= 5, f"Missing eval domain {required_eval_domain}"


def test_eval_has_ignore_traps(eval_rows):
    traps = [r for r in eval_rows if r["expected"]["type"] == "ignore"]
    assert len(traps) >= 15


def test_generator_is_deterministic(tmp_path):
    t1, e1 = generate_datasets(tmp_path / "run1", train_count=40, eval_count=15, seed=123)
    t2, e2 = generate_datasets(tmp_path / "run2", train_count=40, eval_count=15, seed=123)
    assert t1 == t2
    assert e1 == e2
