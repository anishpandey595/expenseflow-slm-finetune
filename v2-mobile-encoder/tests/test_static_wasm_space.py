"""Exhaustive tests (>= 48 cases) for Static HuggingFace Space (onnxruntime-web WASM) & JS-vs-Python parity."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src.bio_tagger import bio_to_entities, parse_indian_amount, tokenize_text
from src.indic_fin_edge import postprocess_outputs, softmax
from src.modeling_spec import BIO_TAGS, decode_subword_bio_to_word_tags

V2_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = V2_DIR / "hf_space_static"
README_MD = STATIC_DIR / "README.md"
INDEX_HTML = STATIC_DIR / "index.html"
STYLE_CSS = STATIC_DIR / "style.css"
APP_JS = STATIC_DIR / "app.js"

NODE_BIN = shutil.which("node")


def _run_node_json(script: str):
    if not NODE_BIN:
        pytest.skip("node not available on PATH")
    proc = subprocess.run(
        [NODE_BIN, "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


# ---------------------------------------------------------------------------
# 1. Static Space Files, YAML Frontmatter & Safety Invariants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("filename", ["README.md", "index.html", "style.css", "app.js"])
def test_static_space_files_exist_and_utf8_no_bom(filename):
    path = STATIC_DIR / filename
    assert path.exists()
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert len(raw) > 50


def test_static_readme_yaml_frontmatter():
    text = README_MD.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    assert "sdk: static" in text
    assert "license: mit" in text
    assert "pinned: false" in text
    assert "sdk: gradio" not in text
    assert "anish595/indic-fin-edge-v2-onnx" in text


def test_static_index_html_links_and_scorecard():
    html_text = INDEX_HTML.read_text(encoding="utf-8")
    assert 'href="style.css"' in html_text
    assert 'src="app.js"' in html_text
    assert "onnxruntime-web@1.20.1/dist/ort.min.js" in html_text
    assert "32.27 MB" in html_text
    assert "3.5910" in html_text
    assert "3.4549" in html_text
    assert "0.9169" in html_text
    assert "0.00%" in html_text


@pytest.mark.parametrize(
    "snippet",
    [
        "ort.env.wasm.numThreads = 1",
        "ort.env.wasm.proxy = false",
        "ort.env.wasm.wasmPaths = WASM_CDN_BASE",
        "BigInt64Array",
        "session.inputNames",
        "caches.open",
        "escapeHtml",
        "SPAM_PROMO_OTP",
        "needsConfirmation",
        "https://huggingface.co/anish595/indic-fin-edge-v2-onnx/resolve/main",
    ],
)
def test_static_js_safety_invariants(snippet):
    js_text = APP_JS.read_text(encoding="utf-8")
    assert snippet in js_text


def test_static_space_has_zero_torch_or_gradio_refs():
    for path in (README_MD, INDEX_HTML, STYLE_CSS, APP_JS):
        txt = path.read_text(encoding="utf-8").lower()
        assert "import torch" not in txt
        assert "import gradio" not in txt
        assert "transformers" not in txt


def test_readme_documents_static_wasm_space():
    v2_readme = (V2_DIR / "README.md").read_text(encoding="utf-8")
    assert "hf_space_static/" in v2_readme
    assert "https://huggingface.co/spaces/anish595/indic-fin-edge-v2-demo" in v2_readme


def test_app_js_passes_node_syntax_check():
    if not NODE_BIN:
        assert "function tokenizeText" in APP_JS.read_text(encoding="utf-8")
        return
    proc = subprocess.run([NODE_BIN, "--check", str(APP_JS)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. Live Node-Executed JS-vs-Python Parity Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "Dear UPI user A/C X3266 debited by 51.00 on date 14Dec26 trf to Pankaj Sehgal",
        "Avl Bal Rs 14,520.00 after Rs 89.00 spent at Zepto Marketplace on Jupiter X3266",
        "Paid Rs. 1,249.50 to swiggy@okaxis via GPay",
        "kal raat coffee pe 180 uda diye",
        "nishtha ne 50 return kiye instamart ke",
        "Jio recharge 299",
        "spotted Rohan 500 until payday for cab",
        "   ",
    ],
)
def test_js_python_tokenize_text_parity(text):
    py_tokens = tokenize_text(text)
    js_tokens = _run_node_json(
        f"const api = require({json.dumps(str(APP_JS))}); "
        f"console.log(JSON.stringify(api.tokenizeText({json.dumps(text)})));"
    )
    assert js_tokens == py_tokens


@pytest.mark.parametrize(
    "raw",
    [
        "Rs. 1,249.50",
        "₹80",
        "INR 500",
        "51.00",
        "14,520.00",
        "no digits here",
        "",
    ],
)
def test_js_python_parse_indian_amount_parity(raw):
    py_val = parse_indian_amount(raw)
    js_val = _run_node_json(
        f"const api = require({json.dumps(str(APP_JS))}); "
        f"console.log(JSON.stringify(api.parseIndianAmount({json.dumps(raw)})));"
    )
    if py_val is None:
        assert js_val is None
    else:
        assert js_val == pytest.approx(py_val)


def test_js_python_encode_wordpiece_parity():
    vocab = {
        "[PAD]": 0,
        "[UNK]": 100,
        "[CLS]": 101,
        "[SEP]": 102,
        "paid": 200,
        "rs": 201,
        ".": 202,
        "500": 203,
        "swiggy": 204,
        "##gy": 205,
        "zep": 206,
        "##to": 207,
    }
    words = ["Paid", "Rs.", "500", "Zepto", "unknownword"]
    enc = _run_node_json(
        f"const api = require({json.dumps(str(APP_JS))}); "
        f"console.log(JSON.stringify(api.encodeWordPiece({json.dumps(words)}, {json.dumps(vocab)}, 16)));"
    )
    assert len(enc["inputIds"]) == 16
    assert len(enc["attentionMask"]) == 16
    assert len(enc["wordIds"]) == 16
    # [CLS], paid, rs, ., 500, zep, ##to, [UNK], [SEP], [PAD]...
    assert enc["inputIds"][:9] == [101, 200, 201, 202, 203, 206, 207, 100, 102]
    assert enc["wordIds"][:9] == [None, 0, 1, 1, 2, 3, 3, 4, None]
    assert enc["attentionMask"][:9] == [1] * 9
    assert enc["attentionMask"][9:] == [0] * 7


@pytest.mark.parametrize(
    ("word_ids", "sub_preds", "num_words"),
    [
        ([None, 0, 1, 1, 2, None], [0, 2, 3, 4, 5, 0], 3),
        ([None, 0, 1, 2, 3, None], [0, 2, 2, 4, 6, 0], 4),
        ([None, 0, 0, 1, None], [0, 1, 2, 2, 0], 2),
        ([None, None], [0, 0], 0),
    ],
)
def test_js_python_decode_bio_orphan_repair_parity(word_ids, sub_preds, num_words):
    py_tags = decode_subword_bio_to_word_tags(word_ids, sub_preds, num_words)
    js_tags = _run_node_json(
        f"const api = require({json.dumps(str(APP_JS))}); "
        f"console.log(JSON.stringify(api.decodeSubwordBioToWordTags({json.dumps(word_ids)}, {json.dumps(sub_preds)}, {num_words})));"
    )
    assert js_tags == py_tags


@pytest.mark.parametrize(
    ("tokens", "bio_tags"),
    [
        (["Paid", "51.00", "to", "Pankaj", "Sehgal", "X3266"], ["O", "B-AMT", "O", "B-MERCH", "I-MERCH", "B-ACC"]),
        (["Avl", "Bal", "14,520.00", "at", "Zepto"], ["O", "O", "B-AMT", "O", "B-MERCH"]),
        (["kal", "coffee", "180"], ["O", "B-MERCH", "B-AMT"]),
        (["promo", "offer"], ["O", "O"]),
    ],
)
def test_js_python_bio_to_entities_parity(tokens, bio_tags):
    py_ent = bio_to_entities(tokens, bio_tags)
    js_ent = _run_node_json(
        f"const api = require({json.dumps(str(APP_JS))}); "
        f"console.log(JSON.stringify(api.bioToEntities({json.dumps(tokens)}, {json.dumps(bio_tags)})));"
    )
    assert js_ent["amount"] == py_ent["amount"]
    assert js_ent["merchant"] == py_ent["merchant"]
    assert js_ent["account"] == py_ent["account"]


def test_js_python_softmax_parity():
    logits = [2.5, -1.0, 0.3, 1.2]
    py_probs = softmax(logits)
    js_probs = _run_node_json(
        f"const api = require({json.dumps(str(APP_JS))}); "
        f"console.log(JSON.stringify(api.softmax({json.dumps(logits)})));"
    )
    assert js_probs == pytest.approx(py_probs, abs=1e-6)


@pytest.mark.parametrize(
    ("task_type", "notif_logits", "voice_logits"),
    [
        ("notification", [0.1, 0.1, 0.1, 8.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),  # SPAM_PROMO_OTP strips entities
        ("notification", [1.2, 0.2, 0.1, 0.0], [0.0] * 6),  # needs_confirmation in [0.45, 0.80)
        ("notification", [8.0, 0.0, 0.0, 0.0], [0.0] * 6),  # high confidence EXPENSE
        ("voice", [0.0] * 4, [0.1, 0.1, 5.0, 0.1, 0.1, 0.1]),  # voice LENT
    ],
)
def test_js_python_spam_guardrail_and_needs_confirmation_parity(task_type, notif_logits, voice_logits):
    tokens = ["Paid", "500", "Myntra"]
    word_ids = [None, 0, 1, 2, None]
    # Subword BIO logits pointing to B-AMT on "500" and B-MERCH on "Myntra"
    bio_logits = [
        [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    py_pred = postprocess_outputs(
        tokens=tokens,
        word_ids=word_ids,
        task_type=task_type,
        notif_logits=notif_logits,
        voice_logits=voice_logits,
        bio_logits=bio_logits,
        latency_ms=1.0,
    )
    js_pred = _run_node_json(
        f"const api = require({json.dumps(str(APP_JS))}); "
        f"console.log(JSON.stringify(api.postprocessOutputs({{"
        f"tokens: {json.dumps(tokens)}, "
        f"wordIds: {json.dumps(word_ids)}, "
        f"taskType: {json.dumps(task_type)}, "
        f"notifLogits: {json.dumps(notif_logits)}, "
        f"voiceLogits: {json.dumps(voice_logits)}, "
        f"bioLogits: {json.dumps(bio_logits)}"
        f"}})));"
    )
    assert js_pred["label"] == py_pred.label
    assert js_pred["needsConfirmation"] == py_pred.needs_confirmation
    assert js_pred["amount"] == py_pred.amount
    assert js_pred["merchant"] == py_pred.merchant
    assert js_pred["bioTags"] == py_pred.bio_tags


# ---------------------------------------------------------------------------
# 3. 3-Tier Confidence Badge, Presets Schema & Auto-Deploy Security Checks
# ---------------------------------------------------------------------------

DEPLOY_SCRIPT = V2_DIR / "scripts" / "deploy_hf_space.ps1"


@pytest.mark.parametrize(
    ("confidence", "expected_tier", "expected_label", "expected_confirm"),
    [
        (0.0, "low", "Low Confidence", True),
        (0.328, "low", "Low Confidence", True),
        (0.449, "low", "Low Confidence", True),
        (0.45, "confirm", "Needs Confirmation", True),
        (0.62, "confirm", "Needs Confirmation", True),
        (0.799, "confirm", "Needs Confirmation", True),
        (0.80, "high", "High Confidence", False),
        (0.965, "high", "High Confidence", False),
    ],
)
def test_js_get_confidence_tier_boundaries(confidence, expected_tier, expected_label, expected_confirm):
    tier = _run_node_json(
        f"const api = require({json.dumps(str(APP_JS))}); "
        f"console.log(JSON.stringify(api.getConfidenceTier({confidence})));"
    )
    assert tier["tier"] == expected_tier
    assert tier["label"] == expected_label
    assert tier["needsConfirmation"] is expected_confirm
    if confidence < 0.45:
        assert tier["label"] != "High Confidence"
        assert "badge-low" in tier["className"]


def test_js_postprocess_low_confidence_renders_low_badge():
    tokens = ["asdf", "123"]
    word_ids = [None, 0, 1, None]
    bio_logits = [[10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 4
    # Near-uniform voice logits (max softmax ~0.24 < 0.45)
    voice_logits = [0.2, 0.0, 0.0, 0.0, 0.0, -0.2]
    pred = _run_node_json(
        f"const api = require({json.dumps(str(APP_JS))}); "
        f"console.log(JSON.stringify(api.postprocessOutputs({{"
        f"tokens: {json.dumps(tokens)}, "
        f"wordIds: {json.dumps(word_ids)}, "
        f"taskType: 'voice', "
        f"notifLogits: [0,0,0,0], "
        f"voiceLogits: {json.dumps(voice_logits)}, "
        f"bioLogits: {json.dumps(bio_logits)}"
        f"}})));"
    )
    assert pred["confidence"] < 0.45
    assert pred["confidenceTier"] == "low"
    assert pred["confidenceLabel"] == "Low Confidence"
    assert pred["needsConfirmation"] is True


def test_style_css_has_low_confidence_badge_styles():
    css_text = STYLE_CSS.read_text(encoding="utf-8")
    assert ".badge-low" in css_text
    assert ".conf-badge.low" in css_text
    assert "var(--red)" in css_text


@pytest.mark.parametrize("preset_idx", list(range(8)))
def test_static_preset_schema_valid(preset_idx):
    presets = _run_node_json(
        f"const api = require({json.dumps(str(APP_JS))}); "
        f"console.log(JSON.stringify(api.PRESETS));"
    )
    assert len(presets) == 8
    preset = presets[preset_idx]
    assert preset["mode"] in {"notification", "voice"}
    assert isinstance(preset["title"], str) and len(preset["title"].strip()) >= 4
    assert isinstance(preset["text"], str) and len(preset["text"].strip()) >= 10
    assert preset["text"].strip() != "Jio recharge 299"


def test_static_presets_use_realistic_dual_head_inputs():
    presets = _run_node_json(
        f"const api = require({json.dumps(str(APP_JS))}); "
        f"console.log(JSON.stringify(api.PRESETS));"
    )
    texts = [p["text"] for p in presets]
    assert "Jio recharge 299" not in texts
    assert any("Jio recharge 299 due tomorrow" in t for t in texts)
    assert any("Paid Rs 299 for Jio recharge" in t for t in texts)


def test_deploy_hf_space_script_exists_and_utf8_no_bom():
    assert DEPLOY_SCRIPT.exists()
    raw = DEPLOY_SCRIPT.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert len(raw) > 500


def test_deploy_hf_space_script_has_zero_hardcoded_tokens():
    import re

    text = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    assert not re.search(r"hf_[A-Za-z0-9]{10,}", text)
    assert "Invoke-GitScrubbed" in text


def test_deploy_hf_space_script_uses_ephemeral_header_push():
    text = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    assert "http.extraHeader=Authorization: Basic" in text
    assert 'git clone' not in text or "$token@" not in text
    assert "https://huggingface.co/spaces/anish595/indic-fin-edge-v2-demo" in text


def test_deploy_hf_space_script_cleans_temp_dir_and_verifies_http_200():
    text = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    assert "hf_space_deploy" in text
    assert "finally" in text
    assert "StatusCode -ne 200" in text
    assert "getConfidenceTier" in text

