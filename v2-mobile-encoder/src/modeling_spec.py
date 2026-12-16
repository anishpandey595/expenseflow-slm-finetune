"""Pure-Python modeling specification, subword BIO alignment, and scoring for Phase 2.

Zero heavy ML dependencies (no torch/transformers/onnxruntime imports) so this module
runs cleanly on low-spec CPU machines and inside lightweight CI environments.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from src.schema import BIO_TAGS, NOTIFICATION_LABELS, VOICE_LABELS

IGNORE_INDEX: int = -100
MAX_INT8_MODEL_MB: float = 45.0
TARGET_HF_REPO: str = "anish595/indic-fin-edge-v2-onnx"
EXTERNAL_GPT2_BASELINE_ID: str = "rawsun00001/banking-sms-json-parser-v8"
DEFAULT_DROPOUT: float = 0.2
DEFAULT_LABEL_SMOOTHING: float = 0.05
DEFAULT_POOLING: str = "mean"
NOTIF_LOSS_WEIGHT: float = 1.0
VOICE_LOSS_WEIGHT: float = 1.4
BIO_LOSS_WEIGHT: float = 1.5
FAST_TOP2_SHORT_NAMES: tuple[str, ...] = ("minilm-l12", "minilm-l6")

NOTIF_LABEL2ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(NOTIFICATION_LABELS)}
ID2NOTIF_LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(NOTIFICATION_LABELS)}

VOICE_LABEL2ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(VOICE_LABELS)}
ID2VOICE_LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(VOICE_LABELS)}

BIO_TAG2ID: dict[str, int] = {tag: idx for idx, tag in enumerate(BIO_TAGS)}
ID2BIO_TAG: dict[int, str] = {idx: tag for idx, tag in enumerate(BIO_TAGS)}

MODEL_CANDIDATES: list[dict[str, Any]] = [
    {
        "short_name": "electra-small",
        "display_name": "ELECTRA-Small",
        "hf_model_id": "google/electra-small-discriminator",
        "tokenizer_type": "WordPiece",
        "use_fp16": True,
        "learning_rate": 5e-5,
        "epochs": 3,
        "dropout": DEFAULT_DROPOUT,
        "label_smoothing": DEFAULT_LABEL_SMOOTHING,
        "pooling": DEFAULT_POOLING,
        "max_grad_norm": 1.0,
        "target_mb": 20.0,
        "approx_int8_mb": 15.0,
    },
    {
        "short_name": "minilm-l6",
        "display_name": "MiniLM-L6-v2",
        "hf_model_id": "sentence-transformers/all-MiniLM-L6-v2",
        "tokenizer_type": "WordPiece",
        "use_fp16": True,
        "learning_rate": 4e-5,
        "epochs": 3,
        "dropout": DEFAULT_DROPOUT,
        "label_smoothing": DEFAULT_LABEL_SMOOTHING,
        "pooling": DEFAULT_POOLING,
        "max_grad_norm": 1.0,
        "target_mb": 30.0,
        "approx_int8_mb": 24.0,
    },
    {
        "short_name": "mobilebert",
        "display_name": "MobileBERT",
        "hf_model_id": "google/mobilebert-uncased",
        "tokenizer_type": "WordPiece",
        "use_fp16": False,  # Strictly FP32 to prevent MobileBERT NaN loss
        "learning_rate": 3e-5,
        "epochs": 3,
        "dropout": DEFAULT_DROPOUT,
        "label_smoothing": DEFAULT_LABEL_SMOOTHING,
        "pooling": DEFAULT_POOLING,
        "max_grad_norm": 1.0,
        "target_mb": 32.0,
        "approx_int8_mb": 26.0,
    },
    {
        "short_name": "minilm-l12",
        "display_name": "MiniLM-L12",
        "hf_model_id": "microsoft/MiniLM-L12-H384-uncased",
        "tokenizer_type": "WordPiece",
        "use_fp16": True,
        "learning_rate": 3e-5,
        "epochs": 3,
        "dropout": DEFAULT_DROPOUT,
        "label_smoothing": DEFAULT_LABEL_SMOOTHING,
        "pooling": DEFAULT_POOLING,
        "max_grad_norm": 1.0,
        "target_mb": 40.0,
        "approx_int8_mb": 34.0,
    },
]


def align_word_bio_to_subwords(
    word_ids: Sequence[Optional[int]],
    word_bio_tags: Sequence[str],
) -> list[int]:
    """Align word-level BIO tags to WordPiece subword ``word_ids``.

    - Special tokens (``word_id is None``) receive ``IGNORE_INDEX`` (-100).
    - The first subword of each word receives ``BIO_TAG2ID[word_bio_tags[word_id]]``.
    - Continuation subwords of the same word receive ``IGNORE_INDEX`` (-100).
    """
    aligned: list[int] = []
    prev_word_id: Optional[int] = None

    for wid in word_ids:
        if wid is None:
            aligned.append(IGNORE_INDEX)
        elif wid != prev_word_id:
            if wid < 0 or wid >= len(word_bio_tags):
                raise IndexError(
                    f"word_id {wid} out of bounds for word_bio_tags of length {len(word_bio_tags)}"
                )
            tag = word_bio_tags[wid]
            if tag not in BIO_TAG2ID:
                raise ValueError(f"Unknown BIO tag {tag!r} at word_id={wid}")
            aligned.append(BIO_TAG2ID[tag])
        else:
            aligned.append(IGNORE_INDEX)
        prev_word_id = wid

    return aligned


def repair_bio_tags(bio_tags: Sequence[str]) -> list[str]:
    """Repair orphan ``I-X`` tags by promoting them to ``B-X``."""
    repaired: list[str] = []
    prev_entity: Optional[str] = None

    for tag in bio_tags:
        if tag not in BIO_TAG2ID:
            repaired.append("O")
            prev_entity = None
            continue
        if tag == "O":
            repaired.append("O")
            prev_entity = None
            continue
        prefix, entity = tag.split("-", 1)
        if prefix == "B":
            repaired.append(tag)
            prev_entity = entity
        elif prefix == "I":
            if prev_entity == entity:
                repaired.append(tag)
            else:
                repaired.append(f"B-{entity}")
            prev_entity = entity
    return repaired


def decode_subword_bio_to_word_tags(
    word_ids: Sequence[Optional[int]],
    subword_pred_ids: Sequence[int],
    num_words: int,
) -> list[str]:
    """Decode subword BIO tag IDs back to word-level BIO strings with orphan repair."""
    if len(word_ids) != len(subword_pred_ids):
        raise ValueError(
            f"Length mismatch: len(word_ids)={len(word_ids)} != "
            f"len(subword_pred_ids)={len(subword_pred_ids)}"
        )
    if num_words < 0:
        raise ValueError("num_words must be non-negative")

    word_tags: list[str] = ["O"] * num_words
    seen_words: set[int] = set()

    for wid, pred_id in zip(word_ids, subword_pred_ids):
        if wid is None or wid in seen_words:
            continue
        if 0 <= wid < num_words:
            word_tags[wid] = ID2BIO_TAG.get(int(pred_id), "O")
            seen_words.add(wid)

    return repair_bio_tags(word_tags)


def compute_composite_score(metrics: dict[str, Any]) -> float:
    """Compute composite selection score:

    ``notif_f1 + voice_f1 + merchant_f1 + amount_em - 2.0 * spam_fpr``.
    """
    notif_f1 = float(
        metrics.get("notif_f1", metrics.get("notification_macro_f1", 0.0))
    )
    voice_f1 = float(
        metrics.get("voice_f1", metrics.get("voice_macro_f1", 0.0))
    )
    merchant_f1 = float(
        metrics.get("merchant_f1", metrics.get("merchant_entity_f1", 0.0))
    )
    amount_em = float(
        metrics.get("amount_em", metrics.get("amount_exact_match", 0.0))
    )
    spam_fpr = float(
        metrics.get("spam_fpr", metrics.get("notification_spam_fpr", 0.0))
    )
    score = notif_f1 + voice_f1 + merchant_f1 + amount_em - 2.0 * spam_fpr
    return round(score, 4)


def export_label_map() -> dict[str, Any]:
    """Return canonical label mappings for ``label_map.json`` in ONNX bundles."""
    return {
        "ignore_index": IGNORE_INDEX,
        "notif_label2id": dict(NOTIF_LABEL2ID),
        "id2notif_label": {str(k): v for k, v in ID2NOTIF_LABEL.items()},
        "voice_label2id": dict(VOICE_LABEL2ID),
        "id2voice_label": {str(k): v for k, v in ID2VOICE_LABEL.items()},
        "bio_tag2id": dict(BIO_TAG2ID),
        "id2bio_tag": {str(k): v for k, v in ID2BIO_TAG.items()},
    }


def identify_head_node_names_from_io(
    nodes: Sequence[dict[str, Any]],
    target_outputs: Sequence[str] = ("notif_logits", "voice_logits", "bio_logits"),
    max_hops: int = 4,
) -> list[str]:
    """Trace backwards from ONNX graph outputs to find ``MatMul``/``Gemm`` head nodes.

    Pure-Python helper (zero ``onnx`` dependency) so selective INT8 quantization
    exclusion logic is unit-testable offline. Each item in ``nodes`` should have
    ``name``, ``op_type``, ``inputs``, and ``outputs`` keys.
    """
    producer_by_tensor: dict[str, dict[str, Any]] = {}
    for node in nodes:
        for out_name in node.get("outputs", ()):
            if out_name:
                producer_by_tensor[out_name] = node

    excluded: list[str] = []
    seen_excluded: set[str] = set()
    frontier: list[tuple[str, int]] = [(out, 0) for out in target_outputs]
    visited_tensors: set[str] = set()

    while frontier:
        tensor_name, depth = frontier.pop(0)
        if tensor_name in visited_tensors or depth > max_hops:
            continue
        visited_tensors.add(tensor_name)
        node = producer_by_tensor.get(tensor_name)
        if node is None:
            continue

        op_type = str(node.get("op_type", ""))
        node_name = str(node.get("name", ""))
        if op_type in {"MatMul", "Gemm"}:
            if node_name and node_name not in seen_excluded:
                seen_excluded.add(node_name)
                excluded.append(node_name)
            # Stop tracing past the head linear layer so backbone stays INT8
            continue

        for inp in node.get("inputs", ()):
            if inp and inp not in visited_tensors:
                frontier.append((inp, depth + 1))

    return excluded
