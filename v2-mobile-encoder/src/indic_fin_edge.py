"""Zero-PyTorch Python Inference SDK & CLI for IndicFin-Edge v2 INT8 ONNX.

Uses only ``onnxruntime``, ``tokenizers`` (Rust fast tokenizer), ``numpy``, and
``huggingface_hub`` at runtime via lazy imports — zero ``torch`` or ``transformers``
dependency. Dependency-injectable ``IndicFinEdgeParser(session, tokenizer)``
supports 100% offline unit testing.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.bio_tagger import bio_to_entities, tokenize_text
from src.modeling_spec import (
    ID2NOTIF_LABEL,
    ID2VOICE_LABEL,
    TARGET_HF_REPO,
    decode_subword_bio_to_word_tags,
)

TaskType = Literal["notification", "voice"]


class EdgePrediction(BaseModel):
    """Structured output returned by ``IndicFinEdgeParser``."""

    model_config = ConfigDict(extra="forbid")

    task_type: TaskType
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    amount: Optional[float] = None
    amount_text: Optional[str] = None
    merchant: Optional[str] = None
    account: Optional[str] = None
    bio_tags: list[str]
    tokens: list[str]
    latency_ms: float = Field(..., ge=0.0)
    needs_confirmation: bool


def softmax(logits: Sequence[float]) -> list[float]:
    """Compute numerically stable softmax probabilities in pure Python."""
    if not logits:
        return []
    max_val = max(float(x) for x in logits)
    exps = [math.exp(float(x) - max_val) for x in logits]
    total = sum(exps)
    if total <= 0.0:
        return [1.0 / len(exps)] * len(exps)
    return [val / total for val in exps]


def _argmax(values: Sequence[float]) -> int:
    best_idx = 0
    best_val = float(values[0])
    for idx in range(1, len(values)):
        val = float(values[idx])
        if val > best_val:
            best_val = val
            best_idx = idx
    return best_idx


def postprocess_outputs(
    *,
    tokens: list[str],
    word_ids: Sequence[Optional[int]],
    task_type: TaskType,
    notif_logits: Sequence[float],
    voice_logits: Sequence[float],
    bio_logits: Sequence[Sequence[float]],
    latency_ms: float,
) -> EdgePrediction:
    """Convert raw ONNX head logits + BIO logits into a validated ``EdgePrediction``."""
    if task_type == "notification":
        id2label = ID2NOTIF_LABEL
        raw_logits = notif_logits
    elif task_type == "voice":
        id2label = ID2VOICE_LABEL
        raw_logits = voice_logits
    else:
        raise ValueError(f"Unsupported task_type: {task_type!r}")

    probs = softmax(raw_logits)
    pred_idx = _argmax(probs)
    label = id2label[pred_idx]
    confidence = round(float(probs[pred_idx]), 4)
    prob_map = {id2label[i]: round(float(p), 4) for i, p in enumerate(probs)}
    needs_confirmation = 0.45 <= confidence <= 0.80

    if not tokens:
        return EdgePrediction(
            task_type=task_type,
            label=label,
            confidence=confidence,
            probabilities=prob_map,
            amount=None,
            amount_text=None,
            merchant=None,
            account=None,
            bio_tags=[],
            tokens=[],
            latency_ms=round(max(0.0, float(latency_ms)), 3),
            needs_confirmation=needs_confirmation,
        )

    subword_pred_ids = [_argmax(step_logits) for step_logits in bio_logits]
    bio_tags = decode_subword_bio_to_word_tags(word_ids, subword_pred_ids, len(tokens))

    # Zero-Leakage Spam Invariant: SPAM_PROMO_OTP never emits entities
    if task_type == "notification" and label == "SPAM_PROMO_OTP":
        bio_tags = ["O"] * len(tokens)
        return EdgePrediction(
            task_type=task_type,
            label=label,
            confidence=confidence,
            probabilities=prob_map,
            amount=None,
            amount_text=None,
            merchant=None,
            account=None,
            bio_tags=bio_tags,
            tokens=tokens,
            latency_ms=round(max(0.0, float(latency_ms)), 3),
            needs_confirmation=needs_confirmation,
        )

    entities = bio_to_entities(tokens, bio_tags)
    return EdgePrediction(
        task_type=task_type,
        label=label,
        confidence=confidence,
        probabilities=prob_map,
        amount=entities["amount"],
        amount_text=entities["amount_text"],
        merchant=entities["merchant"],
        account=entities["account"],
        bio_tags=bio_tags,
        tokens=tokens,
        latency_ms=round(max(0.0, float(latency_ms)), 3),
        needs_confirmation=needs_confirmation,
    )


class IndicFinEdgeParser:
    """Zero-PyTorch ONNX Runtime inference wrapper for IndicFin-Edge v2."""

    def __init__(
        self,
        session: Any,
        tokenizer: Any,
        max_length: int = 128,
    ) -> None:
        self.session = session
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = TARGET_HF_REPO,
        cache_dir: Optional[str | Path] = None,
        max_length: int = 128,
        intra_op_num_threads: int = 2,
    ) -> "IndicFinEdgeParser":
        """Load ``model_int8.onnx`` and ``tokenizer.json`` from HuggingFace or local dir."""
        import onnxruntime as ort
        from tokenizers import Tokenizer

        local_dir = Path(repo_id)
        if local_dir.is_dir():
            onnx_path = local_dir / "model_int8.onnx"
            tok_path = local_dir / "tokenizer.json"
        else:
            from huggingface_hub import hf_hub_download

            onnx_path = Path(
                hf_hub_download(repo_id=repo_id, filename="model_int8.onnx", cache_dir=cache_dir)
            )
            tok_path = Path(
                hf_hub_download(repo_id=repo_id, filename="tokenizer.json", cache_dir=cache_dir)
            )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = int(intra_op_num_threads)
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        tokenizer = Tokenizer.from_file(str(tok_path))
        tokenizer.enable_truncation(max_length=int(max_length))
        tokenizer.enable_padding(length=int(max_length))
        return cls(session=session, tokenizer=tokenizer, max_length=max_length)

    def _encode_pretokenized(
        self, tokens: list[str]
    ) -> tuple[list[int], list[int], list[Optional[int]]]:
        """Encode pre-tokenized words using ``tokenizers.Tokenizer`` or a test mock."""
        enc = self.tokenizer.encode(tokens, is_pretokenized=True)
        ids = list(enc.ids)[: self.max_length]
        mask = list(enc.attention_mask)[: self.max_length]
        wids = list(enc.word_ids)[: self.max_length]
        pad_len = self.max_length - len(ids)
        if pad_len > 0:
            ids.extend([0] * pad_len)
            mask.extend([0] * pad_len)
            wids.extend([None] * pad_len)
        return ids, mask, wids

    def predict(self, text: str, task_type: TaskType = "notification") -> EdgePrediction:
        """Run single-item inference for ``notification`` or ``voice`` text."""
        results = self.predict_batch([text], task_type=task_type)
        return results[0]

    def predict_notification(self, text: str) -> EdgePrediction:
        """Convenience helper for ``task_type='notification'``."""
        return self.predict(text, task_type="notification")

    def predict_voice(self, text: str) -> EdgePrediction:
        """Convenience helper for ``task_type='voice'``."""
        return self.predict(text, task_type="voice")

    def predict_batch(
        self,
        texts: list[str],
        task_type: TaskType = "notification",
    ) -> list[EdgePrediction]:
        """Run batched ONNX inference across ``texts`` and return ``EdgePrediction`` list."""
        if not texts:
            return []

        import numpy as np

        batch_tokens = [tokenize_text(t) for t in texts]
        all_ids: list[list[int]] = []
        all_masks: list[list[int]] = []
        all_wids: list[list[Optional[int]]] = []

        for toks in batch_tokens:
            safe_toks = toks if toks else ["[PAD]"]
            ids, mask, wids = self._encode_pretokenized(safe_toks)
            all_ids.append(ids)
            all_masks.append(mask)
            all_wids.append(wids)

        input_ids_arr = np.asarray(all_ids, dtype=np.int64)
        attention_mask_arr = np.asarray(all_masks, dtype=np.int64)

        t0 = time.perf_counter()
        notif_logits, voice_logits, bio_logits = self.session.run(
            None,
            {
                "input_ids": input_ids_arr,
                "attention_mask": attention_mask_arr,
            },
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = total_ms / len(texts)

        predictions: list[EdgePrediction] = []
        for idx, toks in enumerate(batch_tokens):
            predictions.append(
                postprocess_outputs(
                    tokens=toks,
                    word_ids=all_wids[idx],
                    task_type=task_type,
                    notif_logits=notif_logits[idx].tolist()
                    if hasattr(notif_logits[idx], "tolist")
                    else notif_logits[idx],
                    voice_logits=voice_logits[idx].tolist()
                    if hasattr(voice_logits[idx], "tolist")
                    else voice_logits[idx],
                    bio_logits=bio_logits[idx].tolist()
                    if hasattr(bio_logits[idx], "tolist")
                    else bio_logits[idx],
                    latency_ms=per_item_ms,
                )
            )
        return predictions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="IndicFin-Edge v2 zero-PyTorch INT8 ONNX inference CLI."
    )
    parser.add_argument(
        "--mode",
        choices=["notification", "voice"],
        default="notification",
        help="Dual-head task mode.",
    )
    parser.add_argument("--text", required=True, help="SMS/notification or voice text.")
    parser.add_argument("--repo", default=TARGET_HF_REPO, help="HF repo ID or local dir.")
    args = parser.parse_args()

    edge_parser = IndicFinEdgeParser.from_pretrained(repo_id=args.repo)
    pred = edge_parser.predict(args.text, task_type=args.mode)
    print(pred.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
