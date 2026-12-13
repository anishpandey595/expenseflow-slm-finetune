"""Evaluation engine & dark-theme benchmark chart generator for ExpenseFlow SLM."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.schema import ExpenseExtraction, repair_and_parse_json

# Approximate API pricing (USD per 1M tokens: input, output) for cost-per-10K estimation
MODEL_TOKEN_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "regex_baseline": (0.0, 0.0),
    "finetuned_qwen25_3b_gguf": (0.0, 0.0),
    "gemini_flash": (0.10, 0.40),
    "groq_llama": (0.05, 0.08),
}


def compute_percentile(values: list[float], percentile: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a non-empty list of floats."""
    if not values:
        return 0.0
    sorted_vals = sorted(float(v) for v in values)
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    k = (len(sorted_vals) - 1) * (percentile / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 3)
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return round(d0 + d1, 3)


def estimate_cost_per_10k_usd(
    model_key: str,
    avg_input_tokens: float = 280.0,
    avg_output_tokens: float = 95.0,
    override_usd: float | None = None,
) -> float:
    """Estimate USD cost for 10,000 SMS/Hinglish parses."""
    if override_usd is not None:
        return round(max(0.0, float(override_usd)), 4)

    normalized = model_key.strip().lower()
    in_price, out_price = 0.0, 0.0
    for key, prices in MODEL_TOKEN_PRICING_USD_PER_1M.items():
        if key in normalized:
            in_price, out_price = prices
            break

    total_in_m = (avg_input_tokens * 10_000) / 1_000_000.0
    total_out_m = (avg_output_tokens * 10_000) / 1_000_000.0
    return round((total_in_m * in_price) + (total_out_m * out_price), 4)


def _norm_merchant(name: str | None) -> str:
    if not name:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _merchant_token_f1(gold: str | None, pred: str | None) -> float:
    g_norm = _norm_merchant(gold)
    p_norm = _norm_merchant(pred)
    if not g_norm and not p_norm:
        return 1.0
    if not g_norm or not p_norm:
        return 0.0
    g_tokens = set(g_norm.split())
    p_tokens = set(p_norm.split())
    overlap = len(g_tokens & p_tokens)
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_tokens)
    rec = overlap / len(g_tokens)
    return (2.0 * prec * rec) / (prec + rec)


def _amounts_match(gold: float | None, pred: float | None, rel_tol: float = 0.005, abs_tol: float = 0.01) -> bool:
    if gold is None and pred is None:
        return True
    if gold is None or pred is None:
        return False
    return abs(gold - pred) <= max(abs_tol, rel_tol * abs(gold))


def _macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """Compute macro F1 over all labels appearing in y_true."""
    labels = sorted(set(y_true))
    if not labels:
        return 0.0

    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)

    for t, p in zip(y_true, y_pred):
        if t == p:
            tp[t] += 1
        else:
            fn[t] += 1
            fp[p] += 1

    f1_scores: list[float] = []
    for label in labels:
        denom = (2 * tp[label]) + fp[label] + fn[label]
        f1_scores.append((2.0 * tp[label] / denom) if denom > 0 else 0.0)
    return round(sum(f1_scores) / len(f1_scores), 4)


def evaluate_predictions(
    eval_records: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    model_name: str,
    model_key: str | None = None,
    usd_per_10k_override: float | None = None,
) -> dict[str, Any]:
    """Evaluate model predictions against gold eval records."""
    pred_by_id = {str(p.get("id", idx)): p for idx, p in enumerate(predictions)}
    total = len(eval_records)
    if total == 0:
        raise ValueError("eval_records must not be empty")

    valid_json_count = 0
    exact_match_count = 0
    amount_tol_count = 0
    merchant_f1_scores: list[float] = []
    latencies_ms: list[float] = []

    trap_total = 0
    trap_rejected = 0

    cat_true: list[str] = []
    cat_pred: list[str] = []

    for idx, gold_row in enumerate(eval_records):
        rec_id = str(gold_row.get("id", idx))
        gold = ExpenseExtraction.model_validate(gold_row["expected"])
        pred_entry = pred_by_id.get(rec_id, {})

        latency = pred_entry.get("latency_ms")
        if isinstance(latency, (int, float)) and math.isfinite(latency):
            latencies_ms.append(float(latency))

        raw_out = pred_entry.get("raw_output")
        parsed_dict = pred_entry.get("parsed")

        pred_model: ExpenseExtraction | None = None
        if isinstance(parsed_dict, dict):
            try:
                pred_model = ExpenseExtraction.model_validate(parsed_dict)
            except Exception:  # noqa: BLE001
                pred_model = None
        elif isinstance(raw_out, str):
            pred_model, _ = repair_and_parse_json(raw_out)

        if gold.type == "ignore":
            trap_total += 1
            cat_true.append("ignore")
        else:
            cat_true.append(gold.category or "Other")

        if pred_model is None:
            cat_pred.append("__INVALID__")
            continue

        valid_json_count += 1

        if pred_model.type == "ignore":
            cat_pred.append("ignore")
        else:
            cat_pred.append(pred_model.category or "Other")

        if gold.type == "ignore" and not pred_model.is_transaction and pred_model.type == "ignore":
            trap_rejected += 1

        if pred_model.is_transaction == gold.is_transaction and _amounts_match(gold.amount, pred_model.amount):
            amount_tol_count += 1

        if gold.is_transaction:
            merchant_f1_scores.append(_merchant_token_f1(gold.merchant, pred_model.merchant))

        is_exact = (
            pred_model.is_transaction == gold.is_transaction
            and pred_model.type == gold.type
            and _amounts_match(gold.amount, pred_model.amount, rel_tol=0.0, abs_tol=0.01)
            and pred_model.currency == gold.currency
            and _norm_merchant(pred_model.merchant) == _norm_merchant(gold.merchant)
            and pred_model.category == gold.category
            and pred_model.payment_mode == gold.payment_mode
        )
        if is_exact:
            exact_match_count += 1

    key_for_cost = model_key or model_name
    return {
        "model_name": model_name,
        "total_samples": total,
        "valid_json_count": valid_json_count,
        "json_validity_rate": round(valid_json_count / total, 4),
        "exact_match_accuracy": round(exact_match_count / total, 4),
        "amount_tolerance_accuracy": round(amount_tol_count / total, 4),
        "merchant_f1": round(sum(merchant_f1_scores) / len(merchant_f1_scores), 4) if merchant_f1_scores else 0.0,
        "category_f1": _macro_f1(cat_true, cat_pred),
        "non_transaction_trap_total": trap_total,
        "non_transaction_trap_rejected": trap_rejected,
        "non_transaction_trap_rejection_rate": round(trap_rejected / trap_total, 4) if trap_total > 0 else 1.0,
        "p50_latency_ms": compute_percentile(latencies_ms, 50.0),
        "p95_latency_ms": compute_percentile(latencies_ms, 95.0),
        "estimated_cost_per_10k_usd": estimate_cost_per_10k_usd(
            key_for_cost,
            override_usd=usd_per_10k_override,
        ),
    }


def render_benchmark_chart(results: list[dict[str, Any]], output_path: Path) -> Path:
    """Render a dark-theme grouped bar chart comparing model evaluation metrics."""
    if not results:
        raise ValueError("results must not be empty")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("json_validity_rate", "JSON Validity"),
        ("exact_match_accuracy", "Exact Match"),
        ("amount_tolerance_accuracy", "Amount Acc."),
        ("category_f1", "Category F1"),
        ("non_transaction_trap_rejection_rate", "Trap Rejection"),
    ]
    colors = ["#10B981", "#38BDF8", "#F59E0B", "#A78BFA", "#FB7185"]

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=160)
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#161B22")

    n_metrics = len(metrics)
    n_models = len(results)
    bar_width = 0.78 / max(n_metrics, 1)
    x_positions = list(range(n_models))

    for m_idx, (metric_key, metric_label) in enumerate(metrics):
        offsets = [x + (m_idx - (n_metrics - 1) / 2.0) * bar_width for x in x_positions]
        vals = [round(float(res.get(metric_key, 0.0)) * 100.0, 1) for res in results]
        bars = ax.bar(offsets, vals, width=bar_width * 0.92, label=metric_label, color=colors[m_idx % len(colors)])
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.4,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#E6EDF3",
                fontweight="bold",
            )

    model_labels = [
        f"{r['model_name']}\n(P50: {r.get('p50_latency_ms', 0):.1f}ms | ${r.get('estimated_cost_per_10k_usd', 0):.2f}/10K)"
        for r in results
    ]
    ax.set_xticks(x_positions)
    ax.set_xticklabels(model_labels, fontsize=9.5, color="#E6EDF3")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Score (%)", fontsize=10.5, color="#E6EDF3")
    ax.set_title(
        "ExpenseFlow SLM Benchmark: Indian UPI/Bank SMS & Hinglish Extraction (n=200 Hard Eval)",
        fontsize=12.5,
        fontweight="bold",
        color="#F0F6FC",
        pad=14,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#8B949E")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#30363D")
    ax.spines["bottom"].set_color("#30363D")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return output_path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load UTF-8 JSONL file into a list of dicts."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows
