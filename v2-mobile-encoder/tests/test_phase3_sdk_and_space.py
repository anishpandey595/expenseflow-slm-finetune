"""Exhaustive Phase 3 tests (>= 45 cases): zero-PyTorch SDK, mock ONNX, HF Space, & Kaggle results."""

from __future__ import annotations

import ast
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from src.indic_fin_edge import (
    EdgePrediction,
    IndicFinEdgeParser,
    postprocess_outputs,
    softmax,
)
from src.modeling_spec import BIO_TAG2ID, NOTIF_LABEL2ID, VOICE_LABEL2ID

V2_DIR = Path(__file__).resolve().parent.parent
SDK_PATH = V2_DIR / "src" / "indic_fin_edge.py"
SPACE_APP_PATH = V2_DIR / "hf_space" / "app.py"
SPACE_REQ_PATH = V2_DIR / "hf_space" / "requirements.txt"
SPACE_README_PATH = V2_DIR / "hf_space" / "README.md"
INF_REQ_PATH = V2_DIR / "requirements-inference.txt"
PYPROJECT_PATH = V2_DIR / "pyproject.toml"
KAGGLE_JSON_PATH = V2_DIR / "eval" / "kaggle_head_to_head_results.json"


@dataclass
class _MockEncoding:
    ids: list[int]
    attention_mask: list[int]
    word_ids: list[Optional[int]]


class _MockTokenizer:
    def encode(self, tokens: list[str], is_pretokenized: bool = True) -> _MockEncoding:
        ids = [101] + [1000 + i for i in range(len(tokens))] + [102]
        mask = [1] * len(ids)
        wids: list[Optional[int]] = [None] + list(range(len(tokens))) + [None]
        return _MockEncoding(ids=ids, attention_mask=mask, word_ids=wids)


class _MockSession:
    def __init__(
        self,
        notif_idx: int = 0,
        voice_idx: int = 0,
        amt_word_idx: Optional[int] = None,
        merch_word_idx: Optional[int] = None,
        acc_word_idx: Optional[int] = None,
    ) -> None:
        self.notif_idx = notif_idx
        self.voice_idx = voice_idx
        self.amt_word_idx = amt_word_idx
        self.merch_word_idx = merch_word_idx
        self.acc_word_idx = acc_word_idx
        self.last_batch_size: int = 0

    def run(self, _outputs, feed_dict):
        input_ids = feed_dict["input_ids"]
        bs, seq_len = input_ids.shape
        self.last_batch_size = int(bs)

        notif_logits = np.full((bs, len(NOTIF_LABEL2ID)), -5.0, dtype=np.float32)
        notif_logits[:, self.notif_idx] = 5.0

        voice_logits = np.full((bs, len(VOICE_LABEL2ID)), -5.0, dtype=np.float32)
        voice_logits[:, self.voice_idx] = 5.0

        bio_logits = np.full((bs, seq_len, len(BIO_TAG2ID)), -5.0, dtype=np.float32)
        bio_logits[:, :, BIO_TAG2ID["O"]] = 4.0

        for idx, tag_name in (
            (self.amt_word_idx, "B-AMT"),
            (self.merch_word_idx, "B-MERCH"),
            (self.acc_word_idx, "B-ACC"),
        ):
            if idx is not None and (idx + 1) < seq_len:
                bio_logits[:, idx + 1, BIO_TAG2ID["O"]] = -5.0
                bio_logits[:, idx + 1, BIO_TAG2ID[tag_name]] = 6.0

        return notif_logits, voice_logits, bio_logits


# ---------------------------------------------------------------------------
# 1. Pure-Python softmax
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "logits",
    [
        [0.0, 0.0, 0.0, 0.0],
        [10.0, 0.0, -10.0, -20.0],
        [1000.0, 1001.0, 999.0],
        [-1000.0, -999.0, -1001.0],
    ],
)
def test_softmax_sums_to_one_and_is_stable(logits):
    probs = softmax(logits)
    assert len(probs) == len(logits)
    assert sum(probs) == pytest.approx(1.0, abs=1e-6)
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_softmax_empty_returns_empty():
    assert softmax([]) == []


# ---------------------------------------------------------------------------
# 2. postprocess_outputs & SPAM Guardrail
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("label_idx", "expected_label"),
    [(0, "EXPENSE"), (1, "INCOME"), (2, "BILL_OR_ORDER_ALERT"), (3, "SPAM_PROMO_OTP")],
)
def test_postprocess_notification_labels(label_idx, expected_label):
    tokens = ["Paid", "250", "to", "Swiggy"]
    wids = [None, 0, 1, 2, 3, None]
    n_logits = [-5.0] * 4
    n_logits[label_idx] = 5.0
    v_logits = [0.0] * 6
    b_logits = [[5.0] + [-5.0] * 6 for _ in range(len(wids))]
    pred = postprocess_outputs(
        tokens=tokens,
        word_ids=wids,
        task_type="notification",
        notif_logits=n_logits,
        voice_logits=v_logits,
        bio_logits=b_logits,
        latency_ms=12.5,
    )
    assert isinstance(pred, EdgePrediction)
    assert pred.label == expected_label
    assert pred.confidence > 0.99
    assert pred.needs_confirmation is False


@pytest.mark.parametrize(
    ("label_idx", "expected_label"),
    [(0, "EXPENSE"), (1, "INCOME"), (2, "LENT"), (3, "BORROWED"), (4, "SPLIT_RETURN"), (5, "SAVINGS")],
)
def test_postprocess_voice_labels(label_idx, expected_label):
    tokens = ["Rohan", "ne", "500", "bheje"]
    wids = [None, 0, 1, 2, 3, None]
    n_logits = [0.0] * 4
    v_logits = [-5.0] * 6
    v_logits[label_idx] = 5.0
    b_logits = [[5.0] + [-5.0] * 6 for _ in range(len(wids))]
    pred = postprocess_outputs(
        tokens=tokens,
        word_ids=wids,
        task_type="voice",
        notif_logits=n_logits,
        voice_logits=v_logits,
        bio_logits=b_logits,
        latency_ms=8.1,
    )
    assert pred.task_type == "voice"
    assert pred.label == expected_label


def test_spam_guardrail_strips_noisy_bio_entities():
    tokens = ["Rs", "500", "bonus", "Myntra", "X3266"]
    wids = [None, 0, 1, 2, 3, 4, None]
    n_logits = [-5.0, -5.0, -5.0, 5.0]  # SPAM_PROMO_OTP
    v_logits = [0.0] * 6
    b_logits = [[5.0] + [-5.0] * 6 for _ in range(len(wids))]
    b_logits[2] = [-5.0, 6.0, -5.0, -5.0, -5.0, -5.0, -5.0]  # noisy B-AMT
    b_logits[4] = [-5.0, -5.0, -5.0, 6.0, -5.0, -5.0, -5.0]  # noisy B-MERCH
    b_logits[5] = [-5.0, -5.0, -5.0, -5.0, -5.0, 6.0, -5.0]  # noisy B-ACC

    pred = postprocess_outputs(
        tokens=tokens,
        word_ids=wids,
        task_type="notification",
        notif_logits=n_logits,
        voice_logits=v_logits,
        bio_logits=b_logits,
        latency_ms=5.0,
    )
    assert pred.label == "SPAM_PROMO_OTP"
    assert pred.bio_tags == ["O"] * len(tokens)
    assert pred.amount is None
    assert pred.merchant is None
    assert pred.account is None


def test_postprocess_invalid_task_type_raises():
    with pytest.raises(ValueError, match="Unsupported task_type"):
        postprocess_outputs(
            tokens=["hi"],
            word_ids=[None, 0, None],
            task_type="unknown",  # type: ignore[arg-type]
            notif_logits=[1.0, 0.0, 0.0, 0.0],
            voice_logits=[0.0] * 6,
            bio_logits=[[1.0] + [0.0] * 6] * 3,
            latency_ms=1.0,
        )


# ---------------------------------------------------------------------------
# 3. needs_confirmation Confidence Band Boundary Sweeps
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("target_prob", "expected_flag"),
    [
        (0.44, False),
        (0.45, True),
        (0.62, True),
        (0.80, True),
        (0.81, False),
    ],
)
def test_needs_confirmation_confidence_boundaries(target_prob, expected_flag):
    # For 4 classes with logits [x, 0, 0, 0], exp(x) / (exp(x) + 3) = p => x = ln(3p / (1-p))
    x = math.log((3.0 * target_prob) / (1.0 - target_prob))
    n_logits = [x, 0.0, 0.0, 0.0]
    pred = postprocess_outputs(
        tokens=["Paid", "100"],
        word_ids=[None, 0, 1, None],
        task_type="notification",
        notif_logits=n_logits,
        voice_logits=[0.0] * 6,
        bio_logits=[[5.0] + [-5.0] * 6 for _ in range(4)],
        latency_ms=3.0,
    )
    assert pred.confidence == pytest.approx(target_prob, abs=1e-3)
    assert pred.needs_confirmation is expected_flag


# ---------------------------------------------------------------------------
# 4. Dependency-Injected IndicFinEdgeParser Tests
# ---------------------------------------------------------------------------

def test_parser_predict_notification_extracts_entities():
    # "Paid 250 to Swiggy from X3266" -> tokens: ["Paid", "250", "to", "Swiggy", "from", "X3266"]
    sess = _MockSession(notif_idx=0, amt_word_idx=1, merch_word_idx=3, acc_word_idx=5)
    parser = IndicFinEdgeParser(session=sess, tokenizer=_MockTokenizer(), max_length=32)
    pred = parser.predict_notification("Paid 250 to Swiggy from X3266")
    assert pred.label == "EXPENSE"
    assert pred.amount == pytest.approx(250.0)
    assert pred.merchant == "Swiggy"
    assert pred.account == "X3266"
    assert sess.last_batch_size == 1


def test_parser_predict_voice_extracts_entities():
    # "kal raat coffee pe 180 uda diye" -> tokens: ["kal", "raat", "coffee", "pe", "180", "uda", "diye"]
    sess = _MockSession(voice_idx=0, amt_word_idx=4, merch_word_idx=2)
    parser = IndicFinEdgeParser(session=sess, tokenizer=_MockTokenizer(), max_length=32)
    pred = parser.predict_voice("kal raat coffee pe 180 uda diye")
    assert pred.task_type == "voice"
    assert pred.label == "EXPENSE"
    assert pred.amount == pytest.approx(180.0)
    assert pred.merchant == "coffee"


def test_parser_predict_batch_empty_returns_empty():
    parser = IndicFinEdgeParser(session=_MockSession(), tokenizer=_MockTokenizer())
    assert parser.predict_batch([]) == []


def test_parser_predict_batch_size_4():
    sess = _MockSession(notif_idx=1, amt_word_idx=1)
    parser = IndicFinEdgeParser(session=sess, tokenizer=_MockTokenizer(), max_length=32)
    texts = [
        "Received 100 from A",
        "Received 200 from B",
        "Received 300 from C",
        "Received 400 from D",
    ]
    preds = parser.predict_batch(texts, task_type="notification")
    assert len(preds) == 4
    assert sess.last_batch_size == 4
    assert all(p.label == "INCOME" for p in preds)


@pytest.mark.parametrize("fuzz_text", ["", "   ", "!!!", "Rs 100 " * 80])
def test_parser_handles_fuzz_and_long_inputs(fuzz_text):
    sess = _MockSession(notif_idx=2)
    parser = IndicFinEdgeParser(session=sess, tokenizer=_MockTokenizer(), max_length=32)
    pred = parser.predict_notification(fuzz_text)
    assert pred.label == "BILL_OR_ORDER_ALERT"
    assert len(pred.tokens) == len(pred.bio_tags)


# ---------------------------------------------------------------------------
# 5. Zero-PyTorch & AST Syntax Checks (SDK + HF Space)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("py_path", [SDK_PATH, SPACE_APP_PATH])
def test_python_files_pass_ast_parse_and_have_no_torch(py_path):
    assert py_path.exists()
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported
    assert "transformers" not in imported


@pytest.mark.parametrize("req_path", [SPACE_REQ_PATH, INF_REQ_PATH, PYPROJECT_PATH])
def test_inference_manifests_contain_zero_torch(req_path):
    assert req_path.exists()
    text = req_path.read_text(encoding="utf-8").lower()
    assert "torch" not in text
    assert "transformers" not in text
    assert "onnxruntime" in text
    assert "tokenizers" in text


def test_hf_space_readme_has_valid_yaml_header():
    text = SPACE_README_PATH.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    assert "sdk: gradio" in text
    assert "app_file: app.py" in text
    assert "anish595/indic-fin-edge-v2-onnx" in text


def test_hf_space_app_contains_presets_and_entity_chips():
    text = SPACE_APP_PATH.read_text(encoding="utf-8")
    assert "PRESETS" in text
    assert "Jio recharge 299" in text
    assert "CPUExecutionProvider" in text
    assert "AMOUNT:" in text
    assert "MERCHANT:" in text
    assert "ACCOUNT:" in text


# ---------------------------------------------------------------------------
# 6. Real Verified Kaggle v2.1 Results JSON Integrity
# ---------------------------------------------------------------------------

def test_kaggle_head_to_head_results_json_matches_verified_v21_run():
    assert KAGGLE_JSON_PATH.exists()
    data = json.loads(KAGGLE_JSON_PATH.read_text(encoding="utf-8"))
    assert data["eval_count"] == 1000
    assert data["languages"] == ["en", "hinglish"]
    by_name = {m["short_name"]: m for m in data["models"]}
    assert {"minilm-l6", "minilm-l12"}.issubset(by_name.keys())

    l12 = by_name["minilm-l12"]
    assert l12["int8_mb"] == pytest.approx(32.26)
    assert l12["fp32_mb"] == pytest.approx(126.94)
    assert l12["composite_score"] == pytest.approx(3.3969)
    assert l12["metrics"]["notification_macro_f1"] == pytest.approx(0.9184)
    assert l12["metrics"]["notification_spam_fpr"] == pytest.approx(0.0)
    assert l12["metrics"]["voice_macro_f1"] == pytest.approx(0.7468)
    assert l12["metrics"]["per_language"]["hinglish"]["notification_macro_f1"] == pytest.approx(0.9963)
    assert l12["metrics"]["per_language"]["en"]["voice_macro_f1"] == pytest.approx(0.5266)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"task_type": "other", "label": "EXPENSE", "confidence": 0.9, "probabilities": {}, "bio_tags": [], "tokens": [], "latency_ms": 1.0, "needs_confirmation": False},
        {"task_type": "notification", "label": "EXPENSE", "confidence": 1.2, "probabilities": {}, "bio_tags": [], "tokens": [], "latency_ms": 1.0, "needs_confirmation": False},
        {"task_type": "notification", "label": "EXPENSE", "confidence": -0.1, "probabilities": {}, "bio_tags": [], "tokens": [], "latency_ms": 1.0, "needs_confirmation": False},
        {"task_type": "notification", "label": "EXPENSE", "confidence": 0.9, "probabilities": {}, "bio_tags": [], "tokens": [], "latency_ms": -1.0, "needs_confirmation": False},
    ],
)
def test_edge_prediction_validation_rejects_invalid_fields(bad_kwargs):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        EdgePrediction(**bad_kwargs)


def test_sdk_cli_help_exits_zero():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "src.indic_fin_edge", "--help"],
        cwd=str(V2_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--mode" in proc.stdout
    assert "--text" in proc.stdout


@pytest.mark.parametrize("text", ["", "   ", "Paid 100"])
def test_edge_prediction_roundtrip_json(text):
    sess = _MockSession(notif_idx=0)
    parser = IndicFinEdgeParser(session=sess, tokenizer=_MockTokenizer(), max_length=16)
    pred = parser.predict_notification(text)
    reloaded = EdgePrediction.model_validate_json(pred.model_dump_json())
    assert reloaded.label == pred.label
    assert reloaded.confidence == pred.confidence
