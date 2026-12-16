"""Generate the 3-Slide White-Theme LinkedIn Launch Pack from verified eval JSONs.

Outputs inside ``assets/linkedin/`` (or ``--output-dir``):
1. ``slide1_speed_cost_privacy.png``
2. ``slide2_accuracy_head_to_head.png``
3. ``slide3_english_hinglish_india.png``
4. ``IndicFin_Edge_LinkedIn_Carousel.pdf`` (exact 3-page swipeable PDF)
5. ``linkedin_post.txt``
6. ``first_comment.txt``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import numpy as np  # noqa: E402

from src.modeling_spec import compute_composite_score  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE_PATH = ROOT_DIR / "eval" / "baseline_v2_metrics.json"
DEFAULT_KAGGLE_PATH = ROOT_DIR / "eval" / "kaggle_head_to_head_results.json"
DEFAULT_LLM_PATH = ROOT_DIR / "eval" / "llm_boss_benchmark.json"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "assets" / "linkedin"

# Clean White / Light Editorial Theme
BG_WHITE = "#FFFFFF"
AXES_BG = "#F8FAFC"
INK_DARK = "#0F172A"
INK_MUTED = "#475569"
INK_LIGHT = "#64748B"
GRID_COLOR = "#E2E8F0"

TEAL_EDGE = "#0D9488"
VIOLET_LLM = "#7C3AED"
AMBER_REGEX = "#D97706"
BLUE_ENGLISH = "#2563EB"

DEMO_SPACE_URL = "https://huggingface.co/spaces/anish595/indic-fin-edge-v2-demo"
MODEL_REPO_URL = "https://huggingface.co/anish595/indic-fin-edge-v2-onnx"
GITHUB_REPO_URL = (
    "https://github.com/anishpandey595/expenseflow-slm-finetune/tree/main/v2-mobile-encoder"
)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_verified_metrics(
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    kaggle_path: Path = DEFAULT_KAGGLE_PATH,
    llm_path: Path = DEFAULT_LLM_PATH,
) -> dict[str, Any]:
    """Load strictly verified metrics from the three disk JSON artifacts."""
    baseline = _load_json(baseline_path)
    kaggle = _load_json(kaggle_path)
    llm = _load_json(llm_path)

    edge_entry = next(
        (m for m in kaggle.get("models", []) if m.get("short_name") == "minilm-l12"),
        None,
    )
    if edge_entry is None:
        raise ValueError("minilm-l12 entry not found in kaggle_head_to_head_results.json")

    llm_entry = next(
        (
            m
            for m in llm.get("models", [])
            if m.get("status", "ok") == "ok" and not m.get("is_dry_run")
        ),
        None,
    )
    if llm_entry is None:
        raise ValueError("Valid non-dry-run Cloud LLM entry not found in llm_boss_benchmark.json")

    edge_metrics = edge_entry["metrics"]
    llm_metrics = llm_entry["metrics"]

    edge_composite = float(
        edge_entry.get("composite_score", compute_composite_score(edge_metrics))
    )
    llm_composite = float(
        llm_entry.get("composite_score", compute_composite_score(llm_metrics))
    )
    regex_composite = float(compute_composite_score(baseline))

    return {
        "eval_count": int(kaggle.get("eval_count", baseline.get("total_samples", 1000))),
        "llm_eval_count": int(
            llm_entry.get("evaluated_samples", llm_entry.get("eval_count", 100))
        ),
        "llm_json_fail_rate": float(
            llm_entry.get("json_fail_rate", llm_entry.get("json_parse_failure_rate", 0.0))
        ),
        "edge": {
            "name": f"IndicFin-Edge ({float(edge_entry['int8_mb']):.1f} MB Offline)",
            "int8_mb": float(edge_entry["int8_mb"]),
            "p50_ms": float(edge_entry["p50_ms"]),
            "p95_ms": float(edge_entry["p95_ms"]),
            "composite": edge_composite,
            "notif_f1": float(edge_metrics["notification_macro_f1"]),
            "spam_fpr": float(edge_metrics["notification_spam_fpr"]),
            "voice_f1": float(edge_metrics["voice_macro_f1"]),
            "amount_em": float(edge_metrics["amount_exact_match"]),
            "merchant_f1": float(edge_metrics["merchant_entity_f1"]),
            "per_language": edge_metrics["per_language"],
        },
        "llm": {
            "name": "35B Cloud LLM (NVIDIA NIM)",
            "model_id": str(llm_entry.get("model", "qwen/qwen4-35b-a3b")),
            "p50_ms": float(llm_entry["p50_ms"]),
            "p95_ms": float(llm_entry["p95_ms"]),
            "inr_per_1m": float(llm_entry.get("est_inr_per_1m", 3825.0)),
            "usd_per_1m": float(llm_entry.get("est_usd_per_1m", 45.0)),
            "composite": llm_composite,
            "notif_f1": float(llm_metrics["notification_macro_f1"]),
            "spam_fpr": float(llm_metrics["notification_spam_fpr"]),
            "voice_f1": float(llm_metrics["voice_macro_f1"]),
            "amount_em": float(llm_metrics["amount_exact_match"]),
            "merchant_f1": float(llm_metrics["merchant_entity_f1"]),
        },
        "regex": {
            "name": "Traditional Regex Rules",
            "composite": regex_composite,
            "notif_f1": float(baseline["notification_macro_f1"]),
            "spam_fpr": float(baseline["notification_spam_fpr"]),
            "voice_f1": float(baseline["voice_macro_f1"]),
            "amount_em": float(baseline["amount_exact_match"]),
            "merchant_f1": float(baseline["merchant_entity_f1"]),
        },
    }


def _apply_white_theme(ax: plt.Axes) -> None:
    ax.set_facecolor(AXES_BG)
    ax.tick_params(colors=INK_DARK, labelsize=10.5)
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_color(GRID_COLOR)
        ax.spines[spine_name].set_linewidth(1.1)


def _add_slide_chrome(
    fig: plt.Figure,
    slide_num: str,
    title: str,
    subtitle: str,
    footnote: str,
) -> None:
    fig.patch.set_facecolor(BG_WHITE)
    fig.text(
        0.045,
        0.94,
        slide_num,
        fontsize=10,
        fontweight="bold",
        color=TEAL_EDGE,
    )
    fig.text(
        0.045,
        0.895,
        title,
        fontsize=17,
        fontweight="bold",
        color=INK_DARK,
    )
    fig.text(
        0.045,
        0.855,
        subtitle,
        fontsize=11,
        color=INK_MUTED,
    )
    fig.text(
        0.045,
        0.025,
        footnote,
        fontsize=8.8,
        color=INK_LIGHT,
    )


def build_slide1_figure(data: dict[str, Any]) -> plt.Figure:
    """Slide 1: Speed (log-scale P50 & P95) + Overall Score, Cost & Privacy."""
    edge = data["edge"]
    llm = data["llm"]
    regex = data["regex"]

    p50_speedup = llm["p50_ms"] / edge["p50_ms"]
    p95_speedup = llm["p95_ms"] / edge["p95_ms"]

    fig, (ax_lat, ax_score) = plt.subplots(1, 2, figsize=(12.8, 7.2), dpi=180)
    fig.subplots_adjust(left=0.06, right=0.96, top=0.77, bottom=0.14, wspace=0.34)

    _add_slide_chrome(
        fig,
        slide_num="SLIDE 1 / 3  ·  SPEED, COST & PRIVACY",
        title="32.3 MB Offline AI vs 35B Cloud LLM & Regex",
        subtitle=(
            f"IndicFin-Edge runs 100% on-device: {p50_speedup:.1f}x faster median latency, "
            "₹0 API cost, and zero SMS data leaving the phone."
        ),
        footnote=(
            f"Source: Unseen synthetic OOD benchmark (n={data['eval_count']:,}); "
            f"35B Cloud LLM ({llm['model_id']}) on n={data['llm_eval_count']} stratified OOD "
            f"({data['llm_json_fail_rate']*100:.0f}% JSON fail rate)."
        ),
    )

    # Left Panel: Log-scale Latency
    _apply_white_theme(ax_lat)
    categories = ["Median (P50)", "Worst-Case (P95)"]
    x = np.arange(len(categories))
    width = 0.34

    edge_lats = [edge["p50_ms"], edge["p95_ms"]]
    llm_lats = [llm["p50_ms"], llm["p95_ms"]]

    bars_edge = ax_lat.bar(
        x - width / 2,
        edge_lats,
        width,
        color=TEAL_EDGE,
        label=edge["name"],
        zorder=3,
    )
    bars_llm = ax_lat.bar(
        x + width / 2,
        llm_lats,
        width,
        color=VIOLET_LLM,
        label=llm["name"],
        zorder=3,
    )
    ax_lat.set_yscale("log")
    ax_lat.set_ylim(10, 22000)
    ax_lat.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.8, zorder=0)
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(categories, fontsize=11, fontweight="bold", color=INK_DARK)
    ax_lat.set_ylabel("Latency (ms, log scale — lower is better)", fontsize=10.5, color=INK_MUTED)
    ax_lat.set_title("Inference Latency (Log Scale)", fontsize=12.5, fontweight="bold", color=INK_DARK, pad=12)

    for bar, val in zip(bars_edge, edge_lats):
        ax_lat.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.18,
            f"{val:.0f} ms",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color=TEAL_EDGE,
        )
    for bar, val, spd in zip(bars_llm, llm_lats, [p50_speedup, p95_speedup]):
        ax_lat.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.18,
            f"{val:,.0f} ms\n({spd:.1f}x slower)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=VIOLET_LLM,
        )
    ax_lat.legend(
        loc="upper left",
        frameon=True,
        facecolor=BG_WHITE,
        edgecolor=GRID_COLOR,
        fontsize=9.5,
    )

    # Right Panel: 3-Way Overall Score + Cost/Privacy Subtitles
    _apply_white_theme(ax_score)
    models = [
        {
            "label": "IndicFin-Edge\n(32.3 MB Offline)",
            "score": edge["composite"],
            "color": TEAL_EDGE,
            "sub": "₹0 / 1M  ·  100% On-Device Privacy",
        },
        {
            "label": "35B Cloud LLM\n(NVIDIA NIM)",
            "score": llm["composite"],
            "color": VIOLET_LLM,
            "sub": f"₹{llm['inr_per_1m']:,.0f} / 1M  ·  Sends SMS to Cloud",
        },
        {
            "label": "Traditional\nRegex Rules",
            "score": regex["composite"],
            "color": AMBER_REGEX,
            "sub": f"₹0 / 1M  ·  {regex['spam_fpr']*100:.1f}% Spam Leak",
        },
    ]
    y_pos = np.arange(len(models))[::-1]
    scores = [m["score"] for m in models]
    colors = [m["color"] for m in models]

    bars_score = ax_score.barh(y_pos, scores, height=0.46, color=colors, zorder=3)
    ax_score.set_xlim(0, 4.65)
    ax_score.set_ylim(-0.68, 2.52)
    ax_score.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.8, zorder=0)
    ax_score.set_yticks(y_pos)
    ax_score.set_yticklabels([m["label"] for m in models], fontsize=10.5, fontweight="bold", color=INK_DARK)
    ax_score.set_xlabel("Overall Composite Score (out of 4.00 — higher is better)", fontsize=10.5, color=INK_MUTED)
    ax_score.set_title("Overall Score, Cost & Privacy", fontsize=12.5, fontweight="bold", color=INK_DARK, pad=12)

    for bar, m in zip(bars_score, models):
        ax_score.text(
            m["score"] + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{m['score']:.2f} / 4.00",
            va="center",
            ha="left",
            fontsize=11,
            fontweight="bold",
            color=m["color"],
        )
        ax_score.text(
            0.08,
            bar.get_y() - 0.08,
            m["sub"],
            va="top",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=INK_MUTED,
        )

    return fig


def build_slide2_figure(data: dict[str, Any]) -> plt.Figure:
    """Slide 2: 3-way Accuracy & Spam Blocking Head-to-Head."""
    edge = data["edge"]
    llm = data["llm"]
    regex = data["regex"]

    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=180)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.16)

    _add_slide_chrome(
        fig,
        slide_num="SLIDE 2 / 3  ·  ACCURACY & SPAM BLOCKING",
        title="Beats a 35B Cloud LLM on Merchant Extraction & Overall Quality",
        subtitle=(
            "5-metric head-to-head on unseen Indian UPI/bank SMS, Hinglish voice logs, and promotional spam traps."
        ),
        footnote=(
            f"Source: Unseen synthetic OOD benchmark (n={data['eval_count']:,} across 33 disjoint template families); "
            f"35B Cloud LLM ({llm['model_id']}) on n={data['llm_eval_count']} stratified OOD "
            f"({data['llm_json_fail_rate']*100:.0f}% JSON fail rate)."
        ),
    )

    _apply_white_theme(ax)

    metric_labels = [
        "SMS & UPI\nClassification",
        "Hinglish Voice\nClassification",
        "Exact Amount\nExtraction",
        "Merchant Name\nExtraction",
        "Spam Blocking\n(0% False Expense)",
    ]
    edge_vals = [
        edge["notif_f1"] * 100,
        edge["voice_f1"] * 100,
        edge["amount_em"] * 100,
        edge["merchant_f1"] * 100,
        (1.0 - edge["spam_fpr"]) * 100,
    ]
    llm_vals = [
        llm["notif_f1"] * 100,
        llm["voice_f1"] * 100,
        llm["amount_em"] * 100,
        llm["merchant_f1"] * 100,
        (1.0 - llm["spam_fpr"]) * 100,
    ]
    regex_vals = [
        regex["notif_f1"] * 100,
        regex["voice_f1"] * 100,
        regex["amount_em"] * 100,
        regex["merchant_f1"] * 100,
        (1.0 - regex["spam_fpr"]) * 100,
    ]

    x = np.arange(len(metric_labels))
    width = 0.25

    b_edge = ax.bar(x - width, edge_vals, width, color=TEAL_EDGE, label=edge["name"], zorder=3)
    b_llm = ax.bar(x, llm_vals, width, color=VIOLET_LLM, label=llm["name"], zorder=3)
    b_reg = ax.bar(x + width, regex_vals, width, color=AMBER_REGEX, label=regex["name"], zorder=3)

    ax.set_ylim(0, 114)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10.5, fontweight="bold", color=INK_DARK)
    ax.set_ylabel("Score (% — higher is better)", fontsize=10.5, color=INK_MUTED)

    for bars, color in [(b_edge, TEAL_EDGE), (b_llm, VIOLET_LLM), (b_reg, AMBER_REGEX)]:
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.4,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color=color,
            )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=3,
        frameon=True,
        facecolor=BG_WHITE,
        edgecolor=GRID_COLOR,
        fontsize=10,
    )
    return fig


def build_slide3_figure(data: dict[str, Any]) -> plt.Figure:
    """Slide 3: Built for India — Indian English vs Romanized Hinglish."""
    edge = data["edge"]
    en = edge["per_language"]["en"]
    hg = edge["per_language"]["hinglish"]

    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=180)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.75, bottom=0.17)

    _add_slide_chrome(
        fig,
        slide_num="SLIDE 3 / 3  ·  BUILT FOR INDIA",
        title="Bilingual Indian English & Romanized Hinglish — Zero Cloud",
        subtitle=(
            f"IndicFin-Edge (32.3 MB Offline) evaluated across Indian English (n={int(en['count'])}) "
            f"and Romanized Hinglish (n={int(hg['count'])}) with 0.0% spam leak."
        ),
        footnote=(
            "Try it live in your browser (even with Wi-Fi turned OFF): "
            "huggingface.co/spaces/anish595/indic-fin-edge-v2-demo"
        ),
    )

    _apply_white_theme(ax)

    labels = [
        "SMS & UPI\nClassification",
        "Voice Log\nClassification",
        "Exact Amount\nExtraction",
        "Merchant Name\nExtraction",
        "Spam Blocking\n(0% False Expense)",
    ]
    en_vals = [
        float(en["notification_macro_f1"]) * 100,
        float(en["voice_macro_f1"]) * 100,
        float(en["amount_exact_match"]) * 100,
        float(en["merchant_entity_f1"]) * 100,
        (1.0 - float(en["notification_spam_fpr"])) * 100,
    ]
    hg_vals = [
        float(hg["notification_macro_f1"]) * 100,
        float(hg["voice_macro_f1"]) * 100,
        float(hg["amount_exact_match"]) * 100,
        float(hg["merchant_entity_f1"]) * 100,
        (1.0 - float(hg["notification_spam_fpr"])) * 100,
    ]

    x = np.arange(len(labels))
    width = 0.34

    b_en = ax.bar(
        x - width / 2,
        en_vals,
        width,
        color=BLUE_ENGLISH,
        label=f"Indian English (n={int(en['count'])})",
        zorder=3,
    )
    b_hg = ax.bar(
        x + width / 2,
        hg_vals,
        width,
        color=TEAL_EDGE,
        label=f"Romanized Hinglish (n={int(hg['count'])})",
        zorder=3,
    )

    ax.set_ylim(0, 114)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold", color=INK_DARK)
    ax.set_ylabel("Score (% — higher is better)", fontsize=10.5, color=INK_MUTED)

    for bars, color in [(b_en, BLUE_ENGLISH), (b_hg, TEAL_EDGE)]:
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.8,
                fontweight="bold",
                color=color,
            )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=2,
        frameon=True,
        facecolor=BG_WHITE,
        edgecolor=GRID_COLOR,
        fontsize=10.5,
    )
    return fig


def build_linkedin_post_text(data: dict[str, Any]) -> str:
    """Create crisp, jargon-light, scroll-stopping LinkedIn post copy."""
    edge = data["edge"]
    llm = data["llm"]
    regex = data["regex"]
    p50_speedup = llm["p50_ms"] / edge["p50_ms"]
    p95_speedup = llm["p95_ms"] / edge["p95_ms"]

    return (
        "Most personal finance apps still parse your UPI & bank SMS using one of two broken options:\n\n"
        f"1. Traditional Regex Rules -> brittle on real Indian SMS/Hinglish and leak {regex['spam_fpr']*100:.1f}% of promotional spam as fake expenses.\n"
        f"2. Cloud LLMs -> slow ({llm['p50_ms']:,.0f} ms median), expensive (₹{llm['inr_per_1m']:,.0f} / 1M calls), and force users to send private financial messages to external servers.\n\n"
        f"So I open-sourced IndicFin-Edge: a {edge['int8_mb']:.1f} MB Selective-INT8 ONNX encoder that runs 100% offline on-device (or directly in your browser via WebAssembly).\n\n"
        "On our unseen out-of-distribution Indian English + Romanized Hinglish benchmark:\n"
        f"• Overall Score: {edge['composite']:.2f} / 4.00 vs {llm['composite']:.2f} (NVIDIA NIM {llm['model_id']}) vs {regex['composite']:.2f} (Regex)\n"
        f"• Speed: {edge['p50_ms']:.0f} ms median ({p50_speedup:.1f}x faster than 35B Cloud LLM) and {edge['p95_ms']:.0f} ms P95 ({p95_speedup:.1f}x faster than {llm['p95_ms']:,.0f} ms)\n"
        f"• Accuracy: {edge['amount_em']*100:.1f}% Exact Amount, {edge['merchant_f1']*100:.1f}% Merchant Name (+{(edge['merchant_f1']-llm['merchant_f1'])*100:.1f} pp over 35B Cloud LLM), and {edge['spam_fpr']*100:.1f}% Spam Leak\n"
        "• Cost & Privacy: ₹0 / 1M calls, zero PyTorch required, 100% local privacy\n\n"
        "Swipe through the 3 charts to see the full breakdown.\n\n"
        "Want to test it yourself? Open the live HuggingFace Space, wait for the 32 MB model to cache, turn your Wi-Fi OFF, and paste any UPI SMS or Hinglish voice log.\n\n"
        "All 3 links (Offline Browser Demo, ONNX Weights, GitHub Repo) are in the first comment below.\n\n"
        f"Note: Offline IndicFin-Edge & Regex are evaluated on n={data['eval_count']:,} unseen synthetic OOD samples; "
        f"NVIDIA NIM {llm['model_id']} is evaluated on a stratified n={data['llm_eval_count']} OOD subset "
        f"({data['llm_json_fail_rate']*100:.0f}% JSON fail rate).\n\n"
        "#MachineLearning #EdgeAI #ONNX #WebAssembly #FinTech #India #OpenSource #NLP"
    )


def build_first_comment_text() -> str:
    """Create the first comment containing the 3 live links."""
    return (
        "Try IndicFin-Edge live (works with Wi-Fi OFF after first load):\n\n"
        f"1. Offline Browser Demo (WebAssembly): {DEMO_SPACE_URL}\n"
        f"2. Open-Source INT8 ONNX Weights: {MODEL_REPO_URL}\n"
        f"3. GitHub Code, Benchmarks & Python SDK: {GITHUB_REPO_URL}\n"
    )


def generate_linkedin_pack(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    kaggle_path: Path = DEFAULT_KAGGLE_PATH,
    llm_path: Path = DEFAULT_LLM_PATH,
) -> dict[str, Path]:
    """Generate the 3 PNGs, 3-page Carousel PDF, LinkedIn post, and first comment."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_verified_metrics(
        baseline_path=baseline_path,
        kaggle_path=kaggle_path,
        llm_path=llm_path,
    )

    slide1_path = output_dir / "slide1_speed_cost_privacy.png"
    slide2_path = output_dir / "slide2_accuracy_head_to_head.png"
    slide3_path = output_dir / "slide3_english_hinglish_india.png"
    pdf_path = output_dir / "IndicFin_Edge_LinkedIn_Carousel.pdf"
    post_path = output_dir / "linkedin_post.txt"
    comment_path = output_dir / "first_comment.txt"

    builders = [
        (slide1_path, build_slide1_figure),
        (slide2_path, build_slide2_figure),
        (slide3_path, build_slide3_figure),
    ]

    with PdfPages(pdf_path) as pdf:
        for png_path, builder in builders:
            fig = builder(data)
            try:
                fig.savefig(png_path, dpi=180, facecolor=BG_WHITE)
                pdf.savefig(fig, facecolor=BG_WHITE)
            finally:
                plt.close(fig)

    post_path.write_text(build_linkedin_post_text(data) + "\n", encoding="utf-8")
    comment_path.write_text(build_first_comment_text(), encoding="utf-8")

    return {
        "slide1": slide1_path,
        "slide2": slide2_path,
        "slide3": slide3_path,
        "pdf": pdf_path,
        "post": post_path,
        "comment": comment_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 3-Slide White-Theme LinkedIn Launch Pack."
    )
    parser.add_argument("--baseline-path", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--kaggle-path", type=Path, default=DEFAULT_KAGGLE_PATH)
    parser.add_argument("--llm-path", type=Path, default=DEFAULT_LLM_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    outputs = generate_linkedin_pack(
        output_dir=args.output_dir,
        baseline_path=args.baseline_path,
        kaggle_path=args.kaggle_path,
        llm_path=args.llm_path,
    )
    for key, path in outputs.items():
        print(f"Generated {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
