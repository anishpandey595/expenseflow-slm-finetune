"""Exhaustive Phase 2 pipeline tests (>= 60 cases): modeling_spec, notebook AST & guardrails, and benchmark CLI."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.compare_benchmarks import (
    build_mock_kaggle_results,
    format_markdown_leaderboard,
    render_benchmark_chart,
    run_comparison,
)
from src.kaggle_notebook_builder import build_notebook, build_notebook_dict
from src.modeling_spec import (
    BIO_TAG2ID,
    DEFAULT_DROPOUT,
    DEFAULT_LABEL_SMOOTHING,
    DEFAULT_POOLING,
    EXTERNAL_GPT2_BASELINE_ID,
    FAST_TOP2_SHORT_NAMES,
    ID2BIO_TAG,
    ID2NOTIF_LABEL,
    ID2VOICE_LABEL,
    IGNORE_INDEX,
    MAX_INT8_MODEL_MB,
    MODEL_CANDIDATES,
    NOTIF_LABEL2ID,
    TARGET_HF_REPO,
    VOICE_LABEL2ID,
    align_word_bio_to_subwords,
    compute_composite_score,
    decode_subword_bio_to_word_tags,
    export_label_map,
    repair_bio_tags,
)
from src.schema import BIO_TAGS, NOTIFICATION_LABELS, VOICE_LABELS, validate_bio_sequence

V2_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = V2_DIR / "notebooks" / "train_eval_v2_mobile_encoder.ipynb"
BASELINE_METRICS_PATH = V2_DIR / "eval" / "baseline_v2_metrics.json"


# ---------------------------------------------------------------------------
# 1. Label Maps & Constants
# ---------------------------------------------------------------------------

def test_label_maps_bijective():
    assert len(NOTIF_LABEL2ID) == len(NOTIFICATION_LABELS) == 4
    assert len(VOICE_LABEL2ID) == len(VOICE_LABELS) == 6
    assert len(BIO_TAG2ID) == len(BIO_TAGS) == 7
    assert {ID2NOTIF_LABEL[v] for v in NOTIF_LABEL2ID.values()} == set(NOTIFICATION_LABELS)
    assert {ID2VOICE_LABEL[v] for v in VOICE_LABEL2ID.values()} == set(VOICE_LABELS)
    assert {ID2BIO_TAG[v] for v in BIO_TAG2ID.values()} == set(BIO_TAGS)
    assert IGNORE_INDEX == -100


def test_export_label_map_structure():
    exported = export_label_map()
    assert exported["ignore_index"] == -100
    assert set(exported["notif_label2id"].keys()) == set(NOTIFICATION_LABELS)
    assert set(exported["voice_label2id"].keys()) == set(VOICE_LABELS)
    assert set(exported["bio_tag2id"].keys()) == set(BIO_TAGS)
    assert exported["id2bio_tag"]["0"] == "O"


# ---------------------------------------------------------------------------
# 2. Subword -100 Alignment (Parameterized)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("word_ids", "word_bio_tags", "expected"),
    [
        (
            [None, 0, 1, None],
            ["O", "B-AMT"],
            [-100, 0, 1, -100],
        ),
        (
            [None, 0, 0, 1, 1, 1, None],
            ["B-AMT", "B-MERCH"],
            [-100, 1, -100, 3, -100, -100, -100],
        ),
        (
            [None, 0, 1, 1, 2, 2, 3, None],
            ["O", "B-MERCH", "I-MERCH", "B-ACC"],
            [-100, 0, 3, -100, 4, -100, 5, -100],
        ),
        (
            [None, 0, 1, 2, 3, None],
            ["B-AMT", "I-AMT", "B-ACC", "I-ACC"],
            [-100, 1, 2, 5, 6, -100],
        ),
        (
            [None, None],
            ["O"],
            [-100, -100],
        ),
        (
            [],
            [],
            [],
        ),
        (
            [0, 0, 0],
            ["B-MERCH"],
            [3, -100, -100],
        ),
        (
            [None, 0, 1, 1, 2, None],
            ["O", "O", "O"],
            [-100, 0, 0, -100, 0, -100],
        ),
    ],
)
def test_align_word_bio_to_subwords(word_ids, word_bio_tags, expected):
    assert align_word_bio_to_subwords(word_ids, word_bio_tags) == expected


def test_align_word_bio_out_of_bounds_raises():
    with pytest.raises(IndexError):
        align_word_bio_to_subwords([None, 0, 5], ["O", "B-AMT"])


def test_align_word_bio_unknown_tag_raises():
    with pytest.raises(ValueError, match="Unknown BIO tag"):
        align_word_bio_to_subwords([0], ["B-UNKNOWN"])


# ---------------------------------------------------------------------------
# 3. Subword Decoding & Orphan I-X -> B-X Repair (Parameterized)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("raw_tags", "expected_tags"),
    [
        (["I-AMT", "O"], ["B-AMT", "O"]),
        (["I-MERCH", "I-MERCH"], ["B-MERCH", "I-MERCH"]),
        (["I-ACC", "I-ACC"], ["B-ACC", "I-ACC"]),
        (["O", "I-AMT", "I-AMT"], ["O", "B-AMT", "I-AMT"]),
        (["B-AMT", "I-MERCH", "I-MERCH"], ["B-AMT", "B-MERCH", "I-MERCH"]),
        (["B-MERCH", "I-ACC"], ["B-MERCH", "B-ACC"]),
        (["B-ACC", "I-AMT", "O", "I-MERCH"], ["B-ACC", "B-AMT", "O", "B-MERCH"]),
        (["O", "O", "O"], ["O", "O", "O"]),
        (["B-AMT", "I-AMT", "O", "B-MERCH", "I-MERCH"], ["B-AMT", "I-AMT", "O", "B-MERCH", "I-MERCH"]),
    ],
)
def test_repair_bio_tags_fixes_all_orphans(raw_tags, expected_tags):
    repaired = repair_bio_tags(raw_tags)
    assert repaired == expected_tags
    validate_bio_sequence(repaired)


@pytest.mark.parametrize(
    ("word_ids", "subword_pred_ids", "num_words", "expected"),
    [
        (
            [None, 0, 0, 1, 2, 2, None],
            [0, 1, 0, 2, 3, 4, 0],
            3,
            ["B-AMT", "I-AMT", "B-MERCH"],
        ),
        (
            [None, 0, 1, 1, 2, None],
            [0, 2, 4, 0, 6, 0],
            3,
            ["B-AMT", "B-MERCH", "B-ACC"],
        ),
        (
            [None, 0, 1, 2, None],
            [0, 0, 4, 4, 0],
            3,
            ["O", "B-MERCH", "I-MERCH"],
        ),
        (
            [None, 0, 0, None],
            [0, 6, 0, 0],
            2,
            ["B-ACC", "O"],
        ),
    ],
)
def test_decode_subword_bio_to_word_tags(word_ids, subword_pred_ids, num_words, expected):
    decoded = decode_subword_bio_to_word_tags(word_ids, subword_pred_ids, num_words)
    assert decoded == expected
    validate_bio_sequence(decoded)


def test_decode_subword_bio_length_mismatch_raises():
    with pytest.raises(ValueError, match="Length mismatch"):
        decode_subword_bio_to_word_tags([0, 1], [0], 2)


def test_decode_subword_bio_negative_num_words_raises():
    with pytest.raises(ValueError, match="non-negative"):
        decode_subword_bio_to_word_tags([0], [0], -1)


# ---------------------------------------------------------------------------
# 4. MODEL_CANDIDATES Registry Validation
# ---------------------------------------------------------------------------

def test_model_candidates_count_and_unique_ids():
    assert len(MODEL_CANDIDATES) == 4
    hf_ids = [c["hf_model_id"] for c in MODEL_CANDIDATES]
    assert hf_ids == [
        "google/electra-small-discriminator",
        "sentence-transformers/all-MiniLM-L6-v2",
        "google/mobilebert-uncased",
        "microsoft/MiniLM-L12-H384-uncased",
    ]


@pytest.mark.parametrize("cand", MODEL_CANDIDATES, ids=lambda c: c["short_name"])
def test_model_candidate_budget_and_wordpiece_contract(cand):
    assert cand["tokenizer_type"] == "WordPiece"
    assert cand["target_mb"] < MAX_INT8_MODEL_MB
    assert cand["approx_int8_mb"] < MAX_INT8_MODEL_MB
    assert cand["epochs"] == 3
    assert cand["dropout"] == pytest.approx(DEFAULT_DROPOUT)
    assert cand["label_smoothing"] == pytest.approx(DEFAULT_LABEL_SMOOTHING)
    assert cand["pooling"] == DEFAULT_POOLING
    assert cand["max_grad_norm"] == 1.0
    assert 1e-5 <= cand["learning_rate"] <= 1e-4


def test_fast_top2_short_names():
    assert FAST_TOP2_SHORT_NAMES == ("minilm-l12", "minilm-l6")
    all_names = {c["short_name"] for c in MODEL_CANDIDATES}
    assert set(FAST_TOP2_SHORT_NAMES).issubset(all_names)


def test_mobilebert_enforces_fp32_safety_guardrail():
    mobilebert = next(c for c in MODEL_CANDIDATES if c["short_name"] == "mobilebert")
    assert mobilebert["hf_model_id"] == "google/mobilebert-uncased"
    assert mobilebert["use_fp16"] is False
    assert mobilebert["learning_rate"] == pytest.approx(3e-5)
    assert mobilebert["max_grad_norm"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. Composite Score Math (Parameterized)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        (
            {"notif_f1": 0.9, "voice_f1": 0.9, "merchant_f1": 0.85, "amount_em": 0.95, "spam_fpr": 0.02},
            3.56,
        ),
        (
            {
                "notification_macro_f1": 0.941,
                "voice_macro_f1": 0.926,
                "merchant_entity_f1": 0.896,
                "amount_exact_match": 0.959,
                "notification_spam_fpr": 0.021,
            },
            3.68,
        ),
        (
            {"notif_f1": 1.0, "voice_f1": 1.0, "merchant_f1": 1.0, "amount_em": 1.0, "spam_fpr": 0.0},
            4.0,
        ),
        (
            {"notif_f1": 0.7, "voice_f1": 0.7, "merchant_f1": 0.5, "amount_em": 0.8, "spam_fpr": 0.5},
            1.7,
        ),
        (
            {},
            0.0,
        ),
    ],
)
def test_compute_composite_score(metrics, expected):
    assert compute_composite_score(metrics) == pytest.approx(expected, abs=1e-4)


# ---------------------------------------------------------------------------
# 6. Notebook nbformat v4 + AST Syntax + Mandatory Guardrails
# ---------------------------------------------------------------------------

def test_notebook_file_exists_and_valid_nbformat_v4():
    assert NOTEBOOK_PATH.exists()
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] >= 4
    assert len(nb["cells"]) >= 9


def test_notebook_builder_matches_saved_file(tmp_path):
    built = build_notebook_dict()
    disk = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert built == disk
    out = build_notebook(tmp_path / "test_nb.ipynb")
    assert out.exists()


@pytest.mark.parametrize("cell_idx", list(range(1, 9)))
def test_notebook_code_cell_passes_ast_parse(cell_idx):
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell = nb["cells"][cell_idx]
    assert cell["cell_type"] == "code"
    src_lines = [
        line for line in cell["source"]
        if not line.lstrip().startswith(("!", "%"))
    ]
    ast.parse("".join(src_lines))


@pytest.mark.parametrize(
    "required_snippet",
    [
        'os.environ["CUDA_VISIBLE_DEVICES"] = "0"',
        "HF_TOKEN",
        "DualHeadEdgeEncoder",
        "opset_version=17",
        "quantize_dynamic",
        "QuantType.QUInt8",
        "CPUExecutionProvider",
        "MAX_INT8_MODEL_MB",
        TARGET_HF_REPO,
        EXTERNAL_GPT2_BASELINE_ID,
        "gc.collect()",
        "torch.cuda.empty_cache()",
        "evaluate_predictions",
        "verify_tokenizer_latin_coverage",
        "sum_embeddings / sum_mask",
        "label_smoothing=label_smoothing",
        "dynamo=False",
        "for test_bs in (1, 8):",
        "FAST_TOP2_ONLY = True",
        "google.colab",
        "kaggle_secrets",
        "classification_report",
        "confusion_matrix",
    ],
)
def test_notebook_contains_mandatory_guardrails(required_snippet):
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert required_snippet in all_src


def test_notebook_sets_gpu_lock_before_torch_import():
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell1_src = "".join(nb["cells"][1]["source"])
    assert cell1_src.index("CUDA_VISIBLE_DEVICES") < cell1_src.index("import torch")


# ---------------------------------------------------------------------------
# 7. compare_benchmarks.py Unit & --mock-smoke CLI Tests
# ---------------------------------------------------------------------------

def test_build_mock_kaggle_results_covers_all_4_candidates():
    mock = build_mock_kaggle_results()
    assert mock["is_mock_smoke"] is True
    assert mock["languages"] == ["en", "hinglish"]
    assert len(mock["models"]) == 4
    assert all(m["int8_mb"] < MAX_INT8_MODEL_MB for m in mock["models"])


def test_format_markdown_leaderboard_contains_baseline_and_models():
    baseline = json.loads(BASELINE_METRICS_PATH.read_text(encoding="utf-8"))
    mock = build_mock_kaggle_results()
    md = format_markdown_leaderboard(baseline, mock)
    assert "Layer-0/1 Regex Rules" in md
    for cand in MODEL_CANDIDATES:
        assert cand["display_name"] in md


def test_render_benchmark_chart_creates_valid_png(tmp_path):
    baseline = json.loads(BASELINE_METRICS_PATH.read_text(encoding="utf-8"))
    mock = build_mock_kaggle_results()
    out_png = tmp_path / "bench.png"
    saved = render_benchmark_chart(baseline, mock, out_path=out_png, is_mock=True)
    assert saved.exists()
    data = saved.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_run_comparison_mock_smoke_writes_md_and_png(tmp_path):
    out_png = tmp_path / "chart.png"
    out_md = tmp_path / "table.md"
    md, chart = run_comparison(
        baseline_path=BASELINE_METRICS_PATH,
        chart_path=out_png,
        mock_smoke=True,
        out_md_path=out_md,
    )
    assert chart.exists()
    assert out_md.exists()
    assert "ELECTRA-Small" in md


def test_run_comparison_missing_kaggle_json_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_comparison(
            baseline_path=BASELINE_METRICS_PATH,
            kaggle_path=tmp_path / "missing.json",
            chart_path=tmp_path / "chart.png",
            mock_smoke=False,
        )


def test_compare_benchmarks_cli_mock_smoke(tmp_path):
    out_png = tmp_path / "cli_chart.png"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.compare_benchmarks",
            "--mock-smoke",
            "--out-chart",
            str(out_png),
        ],
        cwd=str(V2_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "MiniLM-L12" in proc.stdout
    assert out_png.exists()
