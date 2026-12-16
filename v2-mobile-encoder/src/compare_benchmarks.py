"""Benchmark comparison CLI merging Layer-0/1 baseline and Kaggle T4 INT8 ONNX results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.modeling_spec import MODEL_CANDIDATES, compute_composite_score  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE_PATH = ROOT_DIR / "eval" / "baseline_v2_metrics.json"
DEFAULT_KAGGLE_PATH = ROOT_DIR / "eval" / "kaggle_head_to_head_results.json"
DEFAULT_LLM_PATH = ROOT_DIR / "eval" / "llm_boss_benchmark.json"
DEFAULT_CHART_PATH = ROOT_DIR / "assets" / "v2_head_to_head_benchmark.png"


def build_mock_kaggle_results() -> dict[str, Any]:
    """Generate deterministic mock head-to-head results for ``--mock-smoke`` CI tests."""
    sample_metrics = [
        (0.9210, 0.0320, 0.9050, 0.9420, 0.8610, 15.2, 6.4),
        (0.9340, 0.0250, 0.9180, 0.9510, 0.8840, 23.8, 8.9),
        (0.9280, 0.0280, 0.9110, 0.9460, 0.8730, 26.1, 11.2),
        (0.9410, 0.0210, 0.9260, 0.9590, 0.8960, 34.0, 14.5),
    ]
    models: list[dict[str, Any]] = []
    for cand, (nf1, sfpr, vf1, aem, mf1, int8_mb, p50) in zip(MODEL_CANDIDATES, sample_metrics):
        metrics = {
            "notification_macro_f1": nf1,
            "notification_spam_fpr": sfpr,
            "voice_macro_f1": vf1,
            "amount_exact_match": aem,
            "merchant_entity_f1": mf1,
        }
        models.append(
            {
                "short_name": cand["short_name"],
                "display_name": cand["display_name"],
                "hf_model_id": cand["hf_model_id"],
                "use_fp16": cand["use_fp16"],
                "fp32_mb": round(int8_mb * 3.6, 2),
                "int8_mb": int8_mb,
                "p50_ms": p50,
                "p95_ms": round(p50 * 1.45, 2),
                "composite_score": compute_composite_score(metrics),
                "metrics": metrics,
            }
        )
    return {
        "eval_count": 1000,
        "languages": ["en", "hinglish"],
        "models": models,
        "is_mock_smoke": True,
    }


def _collect_rows(
    baseline: dict[str, Any],
    kaggle_results: dict[str, Any],
    llm_results: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "name": "Layer-0/1 Regex Rules",
            "int8_mb": 0.0,
            "p50_ms": 0.2,
            "notification_macro_f1": float(baseline["notification_macro_f1"]),
            "notification_spam_fpr": float(baseline["notification_spam_fpr"]),
            "voice_macro_f1": float(baseline["voice_macro_f1"]),
            "amount_exact_match": float(baseline["amount_exact_match"]),
            "merchant_entity_f1": float(baseline["merchant_entity_f1"]),
            "composite_score": compute_composite_score(baseline),
        }
    ]
    for entry in kaggle_results.get("models", []):
        m = entry["metrics"]
        rows.append(
            {
                "name": entry["display_name"],
                "int8_mb": float(entry["int8_mb"]),
                "p50_ms": float(entry["p50_ms"]),
                "notification_macro_f1": float(m["notification_macro_f1"]),
                "notification_spam_fpr": float(m["notification_spam_fpr"]),
                "voice_macro_f1": float(m["voice_macro_f1"]),
                "amount_exact_match": float(m["amount_exact_match"]),
                "merchant_entity_f1": float(m["merchant_entity_f1"]),
                "composite_score": float(
                    entry.get("composite_score", compute_composite_score(m))
                ),
            }
        )
    if llm_results:
        for entry in llm_results.get("models", []):
            if entry.get("is_dry_run") or entry.get("status", "ok") != "ok":
                continue
            m = entry["metrics"]
            base_name = entry.get("display_name", entry.get("model", "Cloud LLM"))
            n_eval = entry.get("evaluated_samples") or entry.get("eval_count")
            if n_eval and int(n_eval) < 1000 and "stratified OOD" not in base_name:
                name_str = f"{base_name} (n={int(n_eval)} stratified OOD)"
            else:
                name_str = base_name
            rows.append(
                {
                    "name": name_str,
                    "int8_mb": -1.0,
                    "p50_ms": float(entry.get("p50_ms", 0.0)),
                    "notification_macro_f1": float(m["notification_macro_f1"]),
                    "notification_spam_fpr": float(m["notification_spam_fpr"]),
                    "voice_macro_f1": float(m["voice_macro_f1"]),
                    "amount_exact_match": float(m["amount_exact_match"]),
                    "merchant_entity_f1": float(m["merchant_entity_f1"]),
                    "composite_score": float(
                        entry.get("composite_score", compute_composite_score(m))
                    ),
                }
            )
    return rows


def format_markdown_leaderboard(
    baseline: dict[str, Any],
    kaggle_results: dict[str, Any],
    llm_results: Optional[dict[str, Any]] = None,
) -> str:
    """Format a crisp Markdown comparison table from baseline + Kaggle (+ optional LLM) results."""
    rows = _collect_rows(baseline, kaggle_results, llm_results=llm_results)
    lines = [
        "| Model | INT8 MB | P50 ms | Notif F1 | Spam FPR | Voice F1 | Amt EM | Merch F1 | Composite |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        if r["int8_mb"] < 0:
            size_str = "Cloud API"
        elif r["int8_mb"] == 0.0:
            size_str = "Rules"
        else:
            size_str = f"{r['int8_mb']:.1f}"
        lines.append(
            f"| {r['name']} | {size_str} | {r['p50_ms']:.1f} | "
            f"{r['notification_macro_f1']:.4f} | {r['notification_spam_fpr']:.4f} | "
            f"{r['voice_macro_f1']:.4f} | {r['amount_exact_match']:.4f} | "
            f"{r['merchant_entity_f1']:.4f} | {r['composite_score']:.4f} |"
        )
    return "\n".join(lines)


def render_benchmark_chart(
    baseline: dict[str, Any],
    kaggle_results: dict[str, Any],
    out_path: Path = DEFAULT_CHART_PATH,
    is_mock: bool = False,
    llm_results: Optional[dict[str, Any]] = None,
) -> Path:
    """Render a dark-theme head-to-head benchmark PNG to ``out_path``."""
    rows = _collect_rows(baseline, kaggle_results, llm_results=llm_results)
    names = [r["name"] for r in rows]
    notif_f1 = [r["notification_macro_f1"] for r in rows]
    voice_f1 = [r["voice_macro_f1"] for r in rows]
    amt_em = [r["amount_exact_match"] for r in rows]
    merch_f1 = [r["merchant_entity_f1"] for r in rows]
    spam_fpr = [r["notification_spam_fpr"] for r in rows]

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=160)
    fig.patch.set_facecolor("#0D1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161B22")
        ax.grid(axis="y", linestyle="--", alpha=0.25, color="#8B949E")

    x = list(range(len(names)))
    width = 0.2
    ax1.bar([i - 1.5 * width for i in x], notif_f1, width, label="Notif F1", color="#38BDF8")
    ax1.bar([i - 0.5 * width for i in x], voice_f1, width, label="Voice F1", color="#10B981")
    ax1.bar([i + 0.5 * width for i in x], amt_em, width, label="Amount EM", color="#F59E0B")
    ax1.bar([i + 1.5 * width for i in x], merch_f1, width, label="Merchant F1", color="#A78BFA")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Score (Higher is Better)")
    ax1.set_title("Classification & BIO Extraction (OOD n=1,000)")
    ax1.legend(loc="lower right", fontsize=8)

    colors = ["#EF4444" if v > 0.10 else "#10B981" for v in spam_fpr]
    bars = ax2.bar(x, spam_fpr, width=0.5, color=colors)
    for bar, r in zip(bars, rows):
        if r["int8_mb"] < 0:
            size_lbl = "Cloud"
        elif r["int8_mb"] == 0.0:
            size_lbl = "Rules"
        else:
            size_lbl = f"{r['int8_mb']:.1f}MB"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.008,
            f"{r['notification_spam_fpr']:.3f}\n({size_lbl})",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#E6EDF3",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylim(0.0, max(0.25, max(spam_fpr) + 0.08))
    ax2.set_ylabel("Spam False Positive Rate (Lower is Better)")
    ax2.set_title("Adversarial Spam FPR & INT8 Model Footprint")

    title_suffix = " [MOCK SMOKE]" if is_mock else ""
    fig.suptitle(
        f"ExpenseFlow v2 Mobile Encoder — Head-to-Head OOD Benchmark{title_suffix}",
        fontsize=12.5,
        fontweight="bold",
        color="#F0F6FC",
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def run_comparison(
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    kaggle_path: Path = DEFAULT_KAGGLE_PATH,
    chart_path: Path = DEFAULT_CHART_PATH,
    mock_smoke: bool = False,
    out_md_path: Optional[Path] = None,
    llm_path: Path = DEFAULT_LLM_PATH,
) -> tuple[str, Path]:
    """Load baseline + Kaggle results (or mock smoke data) and emit Markdown + PNG."""
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    llm_results: Optional[dict[str, Any]] = None
    if mock_smoke:
        kaggle_results = build_mock_kaggle_results()
    else:
        if not kaggle_path.exists():
            raise FileNotFoundError(
                f"Kaggle results not found at {kaggle_path}. Run with --mock-smoke for CI."
            )
        kaggle_results = json.loads(kaggle_path.read_text(encoding="utf-8"))
        if llm_path.exists():
            llm_results = json.loads(llm_path.read_text(encoding="utf-8"))

    markdown = format_markdown_leaderboard(baseline, kaggle_results, llm_results=llm_results)
    if out_md_path is not None:
        out_md_path.parent.mkdir(parents=True, exist_ok=True)
        out_md_path.write_text(markdown + "\n", encoding="utf-8")

    saved_chart = render_benchmark_chart(
        baseline, kaggle_results, out_path=chart_path, is_mock=mock_smoke, llm_results=llm_results
    )
    return markdown, saved_chart


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare v2 Layer-0/1 baseline with Kaggle T4 INT8 ONNX models."
    )
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--kaggle-results", type=Path, default=DEFAULT_KAGGLE_PATH)
    parser.add_argument("--out-chart", type=Path, default=DEFAULT_CHART_PATH)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument(
        "--mock-smoke",
        action="store_true",
        help="Use deterministic mock Kaggle results without requiring GPU output JSON.",
    )
    args = parser.parse_args()

    markdown, chart_path = run_comparison(
        baseline_path=args.baseline,
        kaggle_path=args.kaggle_results,
        chart_path=args.out_chart,
        mock_smoke=args.mock_smoke,
        out_md_path=args.out_md,
    )
    print(markdown)
    print(f"\nSaved benchmark chart: {chart_path}")


if __name__ == "__main__":
    main()
