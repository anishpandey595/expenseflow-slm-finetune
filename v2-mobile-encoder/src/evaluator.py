"""Evaluation metrics and Layer-0/1 baseline runner for v2-mobile-encoder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable

from src.baseline_rules import predict_sample
from src.bio_tagger import bio_to_entities
from src.schema import (
    EdgeTrainingSample,
    LANGUAGES,
    NOTIFICATION_LABELS,
    VOICE_LABELS,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_PATH = ROOT_DIR / "data" / "eval_hard.jsonl"
DEFAULT_OUT_PATH = ROOT_DIR / "eval" / "baseline_v2_metrics.json"


def compute_macro_f1(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
) -> float:
    """Compute unweighted Macro-F1 across ``labels`` (0.0 for classes with 0 support and 0 pred)."""
    if not labels:
        return 0.0
    f1_scores: list[float] = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        denom = 2 * tp + fp + fn
        f1_scores.append((2 * tp / denom) if denom > 0 else 0.0)
    return round(sum(f1_scores) / len(labels), 4)


def compute_spam_fpr(y_true: list[str], y_pred: list[str]) -> float:
    """Fraction of true ``SPAM_PROMO_OTP`` predicted as ``EXPENSE`` or ``INCOME``."""
    spam_indices = [i for i, t in enumerate(y_true) if t == "SPAM_PROMO_OTP"]
    if not spam_indices:
        return 0.0
    false_positives = sum(
        1 for i in spam_indices if y_pred[i] in {"EXPENSE", "INCOME"}
    )
    return round(false_positives / len(spam_indices), 4)


def compute_amount_exact_match(
    gold_amounts: list[float | None],
    pred_amounts: list[float | None],
) -> float:
    """Exact numeric match rate across samples with a ground-truth non-null amount."""
    pairs = [(g, p) for g, p in zip(gold_amounts, pred_amounts) if g is not None]
    if not pairs:
        return 0.0
    matches = sum(
        1 for g, p in pairs if p is not None and abs(float(g) - float(p)) < 1e-4
    )
    return round(matches / len(pairs), 4)


def compute_merchant_f1(
    gold_merchants: list[str | None],
    pred_merchants: list[str | None],
) -> float:
    """Entity-level F1 for extracted merchant strings (case-insensitive normalized)."""
    tp = 0
    fp = 0
    fn = 0
    for g, p in zip(gold_merchants, pred_merchants):
        g_norm = " ".join(g.lower().split()) if g else None
        p_norm = " ".join(p.lower().split()) if p else None
        if g_norm and p_norm:
            if g_norm == p_norm:
                tp += 1
            else:
                fp += 1
                fn += 1
        elif p_norm and not g_norm:
            fp += 1
        elif g_norm and not p_norm:
            fn += 1
    denom = 2 * tp + fp + fn
    return round((2 * tp / denom), 4) if denom > 0 else 0.0


def evaluate_predictions(
    samples: Iterable[EdgeTrainingSample],
    predictions: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Compute full scorecard across heads, BIO entity extraction, and languages."""
    sample_list = list(samples)
    pred_list = list(predictions)
    if len(sample_list) != len(pred_list):
        raise ValueError("samples and predictions must have equal length")

    notif_true, notif_pred = [], []
    voice_true, voice_pred = [], []
    gold_amts, pred_amts = [], []
    gold_merchs, pred_merchs = [], []

    by_lang: dict[str, dict[str, list[Any]]] = {
        lang: {
            "notif_t": [],
            "notif_p": [],
            "voice_t": [],
            "voice_p": [],
            "g_amt": [],
            "p_amt": [],
            "g_merch": [],
            "p_merch": [],
        }
        for lang in LANGUAGES
    }

    for s, p in zip(sample_list, pred_list):
        pred_label = p["label"]
        if "bio_tags" in p and "tokens" in p and len(p["tokens"]) == len(p["bio_tags"]):
            decoded = bio_to_entities(p["tokens"], p["bio_tags"])
            p_amt = p.get("amount") if p.get("amount") is not None else decoded["amount"]
            p_merch = p.get("merchant") if p.get("merchant") is not None else decoded["merchant"]
        else:
            p_amt = p.get("amount")
            p_merch = p.get("merchant")

        gold_amts.append(s.amount)
        pred_amts.append(p_amt)
        gold_merchs.append(s.merchant)
        pred_merchs.append(p_merch)

        bucket = by_lang[s.language]
        bucket["g_amt"].append(s.amount)
        bucket["p_amt"].append(p_amt)
        bucket["g_merch"].append(s.merchant)
        bucket["p_merch"].append(p_merch)

        if s.task_type == "notification":
            notif_true.append(s.label)
            notif_pred.append(pred_label)
            bucket["notif_t"].append(s.label)
            bucket["notif_p"].append(pred_label)
        else:
            voice_true.append(s.label)
            voice_pred.append(pred_label)
            bucket["voice_t"].append(s.label)
            bucket["voice_p"].append(pred_label)

    per_language: dict[str, Any] = {}
    for lang, b in by_lang.items():
        per_language[lang] = {
            "count": len(b["notif_t"]) + len(b["voice_t"]),
            "notification_macro_f1": compute_macro_f1(
                b["notif_t"], b["notif_p"], NOTIFICATION_LABELS
            ) if b["notif_t"] else 0.0,
            "notification_spam_fpr": compute_spam_fpr(b["notif_t"], b["notif_p"]),
            "voice_macro_f1": compute_macro_f1(
                b["voice_t"], b["voice_p"], VOICE_LABELS
            ) if b["voice_t"] else 0.0,
            "amount_exact_match": compute_amount_exact_match(b["g_amt"], b["p_amt"]),
            "merchant_entity_f1": compute_merchant_f1(b["g_merch"], b["p_merch"]),
        }

    return {
        "total_samples": len(sample_list),
        "notification_count": len(notif_true),
        "voice_count": len(voice_true),
        "notification_macro_f1": compute_macro_f1(
            notif_true, notif_pred, NOTIFICATION_LABELS
        ),
        "notification_spam_fpr": compute_spam_fpr(notif_true, notif_pred),
        "voice_macro_f1": compute_macro_f1(voice_true, voice_pred, VOICE_LABELS),
        "amount_exact_match": compute_amount_exact_match(gold_amts, pred_amts),
        "merchant_entity_f1": compute_merchant_f1(gold_merchs, pred_merchs),
        "per_language": per_language,
    }


def load_jsonl_samples(path: Path) -> list[EdgeTrainingSample]:
    """Load and validate JSONL samples from disk."""
    samples: list[EdgeTrainingSample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(EdgeTrainingSample.model_validate_json(line))
    return samples


def run_baseline_evaluation(
    eval_path: Path = DEFAULT_EVAL_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    predictor: Callable[[EdgeTrainingSample], dict[str, Any]] = predict_sample,
) -> dict[str, Any]:
    """Evaluate baseline rules on ``eval_path`` and write JSON scorecard to ``out_path``."""
    samples = load_jsonl_samples(eval_path)
    preds = [predictor(s) for s in samples]
    metrics = evaluate_predictions(samples, preds)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metrics


if __name__ == "__main__":
    scorecard = run_baseline_evaluation()
    print(json.dumps(scorecard, indent=2, ensure_ascii=False))
