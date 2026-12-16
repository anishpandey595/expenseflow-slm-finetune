"""Exhaustive v2.2 tests (>= 40 cases): frozen eval SHA-256, 50/50 train rebalance, selective INT8, & Cloud LLM runner."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.benchmark_llms import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODELS,
    FALLBACK_MODELS,
    PROVIDER_ENV_VARS,
    build_gemini_request,
    build_openai_compat_request,
    build_zero_shot_prompt,
    parse_llm_json_response,
    run_all_providers,
    run_llm_benchmark,
    scrub_secrets,
    stratified_eval_subset,
)
from src.compare_benchmarks import format_markdown_leaderboard, run_comparison
from src.dataset_generator import (
    FROZEN_EVAL_SHA256,
    _EVAL_MERCHANTS,
    _SYNTHETIC_TRAIN_MERCHANTS,
    file_sha256,
    generate_all,
    normalize_text,
)
from src.evaluator import load_jsonl_samples
from src.modeling_spec import (
    BIO_LOSS_WEIGHT,
    NOTIF_LOSS_WEIGHT,
    VOICE_LOSS_WEIGHT,
    identify_head_node_names_from_io,
)

V2_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = V2_DIR / "data" / "train.jsonl"
EVAL_PATH = V2_DIR / "data" / "eval_hard.jsonl"
NOTEBOOK_PATH = V2_DIR / "notebooks" / "train_eval_v2_mobile_encoder.ipynb"
LLM_RUNNER_PATH = V2_DIR / "src" / "benchmark_llms.py"
BASELINE_PATH = V2_DIR / "eval" / "baseline_v2_metrics.json"
KAGGLE_PATH = V2_DIR / "eval" / "kaggle_head_to_head_results.json"


@pytest.fixture(scope="module")
def train_samples():
    return load_jsonl_samples(TRAIN_PATH)


@pytest.fixture(scope="module")
def eval_samples():
    return load_jsonl_samples(EVAL_PATH)


# ---------------------------------------------------------------------------
# 1. Frozen Eval SHA-256 & Train-Only Protection
# ---------------------------------------------------------------------------

def test_eval_hard_sha256_matches_frozen_baseline():
    assert file_sha256(EVAL_PATH) == FROZEN_EVAL_SHA256


def test_generate_all_protects_existing_eval_by_default(tmp_path):
    shutil.copyfile(EVAL_PATH, tmp_path / "eval_hard.jsonl")
    summary = generate_all(output_dir=tmp_path)
    assert summary["mode"] == "train_only"
    assert file_sha256(tmp_path / "eval_hard.jsonl") == FROZEN_EVAL_SHA256
    assert (tmp_path / "train.jsonl").exists()


# ---------------------------------------------------------------------------
# 2. v2.2 50/50 Train Rebalance, >=150 Families & English Voice Support
# ---------------------------------------------------------------------------

def test_train_has_50_50_task_balance_and_150_plus_families(train_samples, eval_samples):
    voice_ratio = sum(1 for s in train_samples if s.task_type == "voice") / len(train_samples)
    assert 0.45 <= voice_ratio <= 0.55

    train_fams = {s.template_family for s in train_samples if s.template_family}
    eval_fams = {s.template_family for s in eval_samples if s.template_family}
    assert len(train_fams) >= 150
    assert train_fams.isdisjoint(eval_fams)

    train_norms = {normalize_text(s.text) for s in train_samples}
    eval_norms = {normalize_text(s.text) for s in eval_samples}
    assert len(train_norms & eval_norms) == 0


@pytest.mark.parametrize("voice_label", ["LENT", "BORROWED", "SAVINGS", "SPLIT_RETURN", "INCOME", "EXPENSE"])
def test_train_english_voice_labels_have_strong_support(train_samples, voice_label):
    count = sum(
        1 for s in train_samples
        if s.task_type == "voice" and s.language == "en" and s.label == voice_label
    )
    assert count >= 600


def test_synthetic_train_merchants_disjoint_from_eval_merchants():
    eval_lower = {m.lower() for m in _EVAL_MERCHANTS}
    synth_lower = {m.lower() for m in _SYNTHETIC_TRAIN_MERCHANTS}
    assert eval_lower.isdisjoint(synth_lower)


def test_train_contains_synthetic_entity_agnostic_merchants(train_samples):
    texts = " ".join(s.text for s in train_samples[:3000])
    hits = sum(1 for m in _SYNTHETIC_TRAIN_MERCHANTS if m in texts)
    assert hits >= 15


# ---------------------------------------------------------------------------
# 3. Selective INT8 Quantization & Loss Rebalancing
# ---------------------------------------------------------------------------

def test_loss_weights_v22():
    assert NOTIF_LOSS_WEIGHT == pytest.approx(1.0)
    assert VOICE_LOSS_WEIGHT == pytest.approx(1.4)
    assert BIO_LOSS_WEIGHT == pytest.approx(1.5)


def test_identify_head_node_names_from_io_gemm_and_matmul():
    nodes = [
        {"name": "/backbone/encoder/MatMul_0", "op_type": "MatMul", "inputs": ["x", "w0"], "outputs": ["h0"]},
        {"name": "/backbone/pooler/Add_0", "op_type": "Add", "inputs": ["h0", "b0"], "outputs": ["pooled"]},
        {"name": "/notif_head/Gemm", "op_type": "Gemm", "inputs": ["pooled", "wn", "bn"], "outputs": ["notif_logits"]},
        {"name": "/voice_head/Gemm", "op_type": "Gemm", "inputs": ["pooled", "wv", "bv"], "outputs": ["voice_logits"]},
        {"name": "/bio_head/MatMul", "op_type": "MatMul", "inputs": ["seq", "wb"], "outputs": ["bio_mm"]},
        {"name": "/bio_head/Add", "op_type": "Add", "inputs": ["bio_mm", "bb"], "outputs": ["bio_logits"]},
    ]
    excluded = identify_head_node_names_from_io(nodes)
    assert set(excluded) == {"/notif_head/Gemm", "/voice_head/Gemm", "/bio_head/MatMul"}
    assert "/backbone/encoder/MatMul_0" not in excluded


def test_identify_head_node_names_handles_empty_graph():
    assert identify_head_node_names_from_io([]) == []


@pytest.mark.parametrize(
    "snippet",
    [
        "nodes_to_exclude=head_nodes_to_exclude",
        "identify_head_node_names_from_io",
        "VOICE_LOSS_WEIGHT",
        "dynamo=False",
        "for test_bs in (1, 8):",
    ],
)
def test_notebook_contains_v22_selective_quant_and_loss_snippets(snippet):
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert snippet in all_src


# ---------------------------------------------------------------------------
# 4. Cloud LLM Boss Benchmark Runner (Zero External Dependencies)
# ---------------------------------------------------------------------------

def test_benchmark_llms_passes_ast_and_uses_zero_cloud_sdks():
    source = LLM_RUNNER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    for forbidden in ("google", "openai", "groq", "anthropic", "torch", "transformers"):
        assert forbidden not in imported


@pytest.mark.parametrize(
    ("raw_text", "task_type", "expected_label", "expected_amt", "expected_ok"),
    [
        ('{"label": "EXPENSE", "amount": 250.5, "merchant": "Swiggy", "account": "X3266"}', "notification", "EXPENSE", 250.5, True),
        ('```json\n{"label": "INCOME", "amount": "1,500", "merchant": "Rohan", "account": null}\n```', "notification", "INCOME", 1500.0, True),
        ('{"label": "SPAM_PROMO_OTP", "amount": 500, "merchant": "Myntra", "account": "X1111"}', "notification", "SPAM_PROMO_OTP", None, True),
        ('{"label": "LENT", "amount": 150, "merchant": "Ram", "account": null}', "voice", "LENT", 150.0, True),
        ('{"label": "SAVINGS", "amount": "₹2,500.50", "merchant": "SIP", "account": null}', "voice", "SAVINGS", 2500.5, True),
        ('{"label": "BILL_OR_ORDER_ALERT", "amount": null, "merchant": "Airtel", "account": "X3266"}', "notification", "BILL_OR_ORDER_ALERT", None, True),
        ('{"label": "SPLIT_RETURN", "amount": 50, "merchant": "Nishtha", "account": null}', "voice", "SPLIT_RETURN", 50.0, True),
        ('{"label": "BORROWED", "amount": 1000, "merchant": "Meera", "account": null}', "voice", "BORROWED", 1000.0, True),
        ('{"label": "BOGUS_LABEL", "amount": 99, "merchant": "Tea", "account": null}', "voice", "EXPENSE", 99.0, True),
        ("not valid json at all", "notification", "BILL_OR_ORDER_ALERT", None, False),
        ("not valid json at all", "voice", "EXPENSE", None, False),
        ("[1, 2, 3]", "notification", "BILL_OR_ORDER_ALERT", None, False),
    ],
)
def test_parse_llm_json_response_cases(raw_text, task_type, expected_label, expected_amt, expected_ok):
    pred, ok = parse_llm_json_response(raw_text, task_type)
    assert ok is expected_ok
    assert pred["label"] == expected_label
    if expected_amt is None:
        assert pred["amount"] is None
    else:
        assert pred["amount"] == pytest.approx(expected_amt)


def test_stratified_eval_subset_full_when_limit_zero(eval_samples):
    sub = stratified_eval_subset(eval_samples, limit=0)
    assert len(sub) == len(eval_samples)


def test_run_llm_benchmark_caller_override_computes_metrics(tmp_path):
    out_json = tmp_path / "override.json"
    res = run_llm_benchmark(
        provider="gemini",
        eval_path=EVAL_PATH,
        out_path=out_json,
        limit=8,
        caller_override=lambda _p: '{"label": "EXPENSE", "amount": 100.0, "merchant": "Test", "account": null}',
    )
    assert res["eval_count"] == 8
    assert res["json_parse_failure_rate"] == 0.0
    assert res["est_cost_1m_usd"] > 0.0


def test_stratified_eval_subset_balances_tasks_and_languages(eval_samples):
    sub = stratified_eval_subset(eval_samples, limit=40)
    assert len(sub) == 40
    assert sum(1 for s in sub if s.task_type == "notification") == 20
    assert sum(1 for s in sub if s.task_type == "voice") == 20
    assert sum(1 for s in sub if s.language == "en") == 20
    assert sum(1 for s in sub if s.language == "hinglish") == 20


def test_build_zero_shot_prompt_covers_both_heads(eval_samples):
    notif_sample = next(s for s in eval_samples if s.task_type == "notification")
    voice_sample = next(s for s in eval_samples if s.task_type == "voice")
    assert "SPAM_PROMO_OTP" in build_zero_shot_prompt(notif_sample)
    assert "SPLIT_RETURN" in build_zero_shot_prompt(voice_sample)


def test_run_llm_benchmark_missing_key_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        run_llm_benchmark(provider="gemini", eval_path=EVAL_PATH, out_path=tmp_path / "out.json", limit=5)


def test_run_llm_benchmark_dry_run_and_cli(tmp_path):
    out_json = tmp_path / "llm.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.benchmark_llms",
            "--provider",
            "groq",
            "--limit",
            "12",
            "--dry-run",
            "--out",
            str(out_json),
        ],
        cwd=str(V2_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "groq" in proc.stdout
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["models"][0]["eval_count"] == 12
    assert data["models"][0]["is_dry_run"] is True


def test_compare_benchmarks_merges_live_llm_results(tmp_path):
    llm_json = tmp_path / "llm.json"
    llm_json.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "display_name": "Gemini (gemini-2.5-flash)",
                        "is_dry_run": False,
                        "p50_ms": 420.0,
                        "composite_score": 3.45,
                        "metrics": {
                            "notification_macro_f1": 0.94,
                            "notification_spam_fpr": 0.01,
                            "voice_macro_f1": 0.88,
                            "amount_exact_match": 0.96,
                            "merchant_entity_f1": 0.69,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_png = tmp_path / "merged.png"
    md, chart = run_comparison(
        baseline_path=BASELINE_PATH,
        kaggle_path=KAGGLE_PATH,
        chart_path=out_png,
        llm_path=llm_json,
    )
    assert "Gemini (gemini-2.5-flash)" in md
    assert "Cloud API" in md
    assert chart.exists()


# ---------------------------------------------------------------------------
# 5. Multi-Provider Cloud LLM, Security & v2.2 Launch Lock-In Verification
# ---------------------------------------------------------------------------

def test_nvidia_provider_config_and_payload_builder():
    assert PROVIDER_ENV_VARS["nvidia"] == "NVIDIA_API_KEY"
    assert DEFAULT_MODELS["nvidia"]
    assert FALLBACK_MODELS["nvidia"]
    req = build_openai_compat_request(
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "Classify this SMS",
        DEFAULT_MODELS["nvidia"],
        "nvapi-dummy-test-token",
    )
    assert req.full_url == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert req.get_header("Authorization") == "Bearer nvapi-dummy-test-token"
    body = json.loads(req.data.decode("utf-8"))
    assert body["model"] == DEFAULT_MODELS["nvidia"]
    assert body["temperature"] == 0.0


def test_gemini_request_uses_header_not_query_string():
    dummy_key = "AIzaDummyTestKey1234567890"
    req = build_gemini_request("hello", "gemini-2.5-flash", dummy_key)
    assert dummy_key not in req.full_url
    assert "?key=" not in req.full_url
    assert req.get_header("X-goog-api-key") == dummy_key


@pytest.mark.parametrize(
    "raw_secret",
    [
        "gsk_abc1234567890xyz",
        "AIzaSyDummyKeyValue123456",
        "nvapi-dummy1234567890abcd",
    ],
)
def test_scrub_secrets_redacts_api_keys(raw_secret):
    msg = f"HTTP 401 failed with token {raw_secret} in header"
    cleaned = scrub_secrets(msg, [raw_secret])
    assert raw_secret not in cleaned
    assert "[REDACTED]" in cleaned


def test_run_all_providers_skips_missing_keys_and_isolates_errors(monkeypatch, tmp_path):
    for env_var in PROVIDER_ENV_VARS.values():
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-fake-for-isolation-test")

    def _boom(*_args, **_kwargs):
        raise RuntimeError("boom with nvapi-fake-for-isolation-test")

    monkeypatch.setattr("src.benchmark_llms._call_provider_with_retry", _boom)
    out_json = tmp_path / "all_out.json"
    results = run_all_providers(eval_path=EVAL_PATH, out_path=out_json, limit=4, request_delay_s=0.0)
    assert len(results) == 1
    assert results[0]["provider"] == "nvidia"
    assert results[0]["status"] == "error"
    assert "nvapi-fake-for-isolation-test" not in results[0]["error"]


def test_compare_benchmarks_annotates_stratified_and_skips_errors(tmp_path):
    llm_json = tmp_path / "llm_multi.json"
    llm_json.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "provider": "nvidia",
                        "display_name": "NVIDIA NIM (qwen/qwen4-35b-a3b)",
                        "status": "ok",
                        "evaluated_samples": 100,
                        "is_dry_run": False,
                        "p50_ms": 1400.0,
                        "composite_score": 1.76,
                        "metrics": {
                            "notification_macro_f1": 0.54,
                            "notification_spam_fpr": 0.0,
                            "voice_macro_f1": 0.40,
                            "amount_exact_match": 0.39,
                            "merchant_entity_f1": 0.43,
                        },
                    },
                    {
                        "provider": "groq",
                        "display_name": "Groq (llama-3.3-70b-versatile)",
                        "status": "error",
                        "evaluated_samples": 0,
                        "is_dry_run": False,
                        "error": "HTTP 429",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    out_png = tmp_path / "multi.png"
    md, chart = run_comparison(
        baseline_path=BASELINE_PATH,
        kaggle_path=KAGGLE_PATH,
        chart_path=out_png,
        llm_path=llm_json,
    )
    assert "NVIDIA NIM (qwen/qwen4-35b-a3b) (n=100 stratified OOD)" in md
    assert "Groq" not in md
    assert chart.exists()


def test_v22_kaggle_winner_meets_launch_thresholds():
    data = json.loads(KAGGLE_PATH.read_text(encoding="utf-8"))
    winner = next(m for m in data["models"] if m["short_name"] == "minilm-l12")
    metrics = winner["metrics"]
    assert winner["composite_score"] >= 3.55
    assert metrics["voice_macro_f1"] >= 0.90
    assert metrics["notification_spam_fpr"] == 0.0
    assert metrics["amount_exact_match"] >= 0.96
    assert metrics["merchant_entity_f1"] >= 0.80
    assert winner["int8_mb"] < 35.0


def test_hf_space_app_passes_ast_and_zero_torch():
    app_path = V2_DIR / "hf_space" / "app.py"
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    for forbidden in ("torch", "transformers", "openai", "groq", "google"):
        assert forbidden not in imported
    assert "32.27 MB" in source


@pytest.mark.parametrize(
    "needle",
    [
        "3.5910",
        "32.27 MB",
        "v2.0 → v2.1 → v2.2",
        "NVIDIA NIM",
        "0cb557dbeb86d3847dbdf1db6370c9953f742cbf8e95c1e935004d28b9c83123",
        "rawsun00001/banking-sms-json-parser-v8",
    ],
)
def test_readme_contains_verified_v22_launch_sections(needle):
    readme_text = (V2_DIR / "README.md").read_text(encoding="utf-8")
    assert needle in readme_text


def test_contributing_tasks_lists_v23_tracks():
    contrib_text = (V2_DIR / "CONTRIBUTING_TASKS.md").read_text(encoding="utf-8")
    assert "v2.3" in contrib_text
    assert "ONNX Runtime Web" in contrib_text
    assert "Static QDQ Quantization" in contrib_text


def test_benchmark_llms_uses_fair_max_tokens_and_json_mode():
    assert DEFAULT_MAX_TOKENS >= 512
    req_json = build_openai_compat_request(
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "Classify",
        DEFAULT_MODELS["nvidia"],
        "nvapi-dummy-token",
    )
    body_json = json.loads(req_json.data.decode("utf-8"))
    assert body_json["max_tokens"] >= 512
    assert body_json["response_format"] == {"type": "json_object"}

    req_plain = build_openai_compat_request(
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "Classify",
        DEFAULT_MODELS["nvidia"],
        "nvapi-dummy-token",
        use_json_mode=False,
    )
    body_plain = json.loads(req_plain.data.decode("utf-8"))
    assert "response_format" not in body_plain


def test_parse_llm_json_response_strips_think_tags():
    raw = '<think>reasoning step</think>\n{"label": "EXPENSE", "amount": 120, "merchant": "Swiggy", "account": null}'
    pred, ok = parse_llm_json_response(raw, "notification")
    assert ok is True
    assert pred["label"] == "EXPENSE"
    assert pred["amount"] == pytest.approx(120.0)
    assert pred["merchant"] == "Swiggy"


def test_saved_llm_boss_benchmark_has_fair_low_json_fail_rate():
    llm_path = V2_DIR / "eval" / "llm_boss_benchmark.json"
    assert llm_path.exists()
    data = json.loads(llm_path.read_text(encoding="utf-8"))
    ok_models = [m for m in data.get("models", []) if m.get("status") == "ok" and not m.get("is_dry_run")]
    assert len(ok_models) >= 1
    assert any(m["evaluated_samples"] == 100 and m["json_fail_rate"] <= 0.10 for m in ok_models)


def test_readme_contains_fair_cloud_llm_numbers():
    readme_text = (V2_DIR / "README.md").read_text(encoding="utf-8")
    assert "1727.01" in readme_text
    assert "3.4549" in readme_text
    assert "4.0%` JSON fail rate" in readme_text


