"""Programmatic builder for the Phase 2 Kaggle T4 4-Model Head-to-Head & INT8 ONNX notebook."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_NOTEBOOK_PATH = ROOT_DIR / "notebooks" / "train_eval_v2_mobile_encoder.ipynb"


def _md_cell(source: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def _code_cell(source: str) -> dict[str, Any]:
    lines = source.strip().splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + ("\n" if i < len(lines) - 1 else "") for i, line in enumerate(lines)],
    }


def build_notebook_dict() -> dict[str, Any]:
    """Construct the nbformat v4 dictionary for ``train_eval_v2_mobile_encoder.ipynb``."""
    cells: list[dict[str, Any]] = []

    cells.append(_md_cell("""
# ExpenseFlow v2 Mobile Encoder — Phase 2 Kaggle T4 Head-to-Head & INT8 ONNX Pipeline

Trains and benchmarks **4 sub-35 MB WordPiece Dual-Head Encoders** head-to-head on **25,000** Latin-script (`en` + `hinglish`) training samples and evaluates on **1,000** strictly template-disjoint OOD adversarial samples (`data/eval_hard.jsonl`):

1. `google/electra-small-discriminator` (~15 MB INT8)
2. `sentence-transformers/all-MiniLM-L6-v2` (~24 MB INT8)
3. `google/mobilebert-uncased` (~26 MB INT8, **strictly FP32** to prevent NaN loss)
4. `microsoft/MiniLM-L12-H384-uncased` (~34 MB INT8)

Exports each model to **ONNX opset 17 + Dynamic INT8 (`QUInt8`)**, verifies PyTorch-vs-ONNX parity, benchmarks CPU P50/P95 latency, evaluates external GPT-2 baseline (`rawsun00001/banking-sms-json-parser-v8`), and pushes the `<45 MB` winner to `anish595/indic-fin-edge-v2-onnx`.
"""))

    # Cell 1: GPU Lock + Dependencies
    cells.append(_code_cell("""
# Cell 1: GPU Lock (MUST run before importing torch) + Kaggle dependencies
import os
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Equivalent to: pip install -q transformers onnx onnxruntime onnxscript accelerate scikit-learn
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "transformers", "onnx", "onnxruntime", "onnxscript",
    "accelerate", "scikit-learn", "huggingface_hub",
])

import torch
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
"""))

    # Cell 2: HF_TOKEN (Kaggle + Colab) + Git Clone + Dataset Verification
    cells.append(_code_cell("""
# Cell 2: Universal Kaggle/Colab HF_TOKEN + Repo Clone + Dataset Verification
import json
import os
import subprocess
import sys
from pathlib import Path

HF_TOKEN = os.environ.get("HF_TOKEN", "")
if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN") or ""
        if HF_TOKEN:
            print("Loaded HF_TOKEN from Kaggle Secrets.")
    except Exception:
        pass
if not HF_TOKEN:
    try:
        from google.colab import userdata
        HF_TOKEN = userdata.get("HF_TOKEN") or ""
        if HF_TOKEN:
            print("Loaded HF_TOKEN from Google Colab Secrets.")
    except Exception:
        pass
if not HF_TOKEN:
    print("HF_TOKEN not found in env/Kaggle/Colab secrets (HF push will be skipped).")

WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/content")
REPO_DIR = WORK_ROOT / "expenseflow-slm-finetune"
if not REPO_DIR.exists():
    subprocess.check_call([
        "git", "clone", "--depth", "1",
        "https://github.com/anishpandey595/expenseflow-slm-finetune.git",
        str(REPO_DIR),
    ])

V2_DIR = REPO_DIR / "v2-mobile-encoder"
if str(V2_DIR) not in sys.path:
    sys.path.insert(0, str(V2_DIR))

from src.dataset_generator import normalize_text
from src.evaluator import evaluate_predictions, load_jsonl_samples
from src.modeling_spec import (
    BIO_LOSS_WEIGHT,
    BIO_TAG2ID,
    DEFAULT_DROPOUT,
    DEFAULT_LABEL_SMOOTHING,
    EXTERNAL_GPT2_BASELINE_ID,
    FAST_TOP2_SHORT_NAMES,
    ID2BIO_TAG,
    ID2NOTIF_LABEL,
    ID2VOICE_LABEL,
    IGNORE_INDEX,
    MAX_INT8_MODEL_MB,
    MODEL_CANDIDATES,
    NOTIF_LABEL2ID,
    NOTIF_LOSS_WEIGHT,
    TARGET_HF_REPO,
    VOICE_LABEL2ID,
    VOICE_LOSS_WEIGHT,
    align_word_bio_to_subwords,
    compute_composite_score,
    decode_subword_bio_to_word_tags,
    export_label_map,
    identify_head_node_names_from_io,
)
from src.schema import LANGUAGES, NOTIFICATION_LABELS, VOICE_LABELS

train_samples = load_jsonl_samples(V2_DIR / "data" / "train.jsonl")
eval_samples = load_jsonl_samples(V2_DIR / "data" / "eval_hard.jsonl")

assert len(train_samples) == 25_000, f"Expected 25000 train, got {len(train_samples)}"
assert len(eval_samples) == 1_000, f"Expected 1000 eval, got {len(eval_samples)}"
assert set(LANGUAGES) == {"en", "hinglish"}, f"Unexpected LANGUAGES: {LANGUAGES}"
assert {s.language for s in train_samples} == {"en", "hinglish"}
assert {s.language for s in eval_samples} == {"en", "hinglish"}

train_norms = {normalize_text(s.text) for s in train_samples}
eval_norms = {normalize_text(s.text) for s in eval_samples}
assert len(train_norms & eval_norms) == 0, "Train/Eval text overlap detected!"

train_fams = {s.template_family for s in train_samples}
eval_fams = {s.template_family for s in eval_samples}
assert train_fams.isdisjoint(eval_fams), "Template family leakage detected!"

print(
    f"Verified: {len(train_samples)} train ({len(train_fams)} families) | "
    f"{len(eval_samples)} OOD eval ({len(eval_fams)} families) | 0 overlap"
)
"""))

    # Cell 3: DualHeadEdgeEncoder (Attention-Masked Mean Pooling) + Masked Multi-Task Loss
    cells.append(_code_cell("""
# Cell 3: Branchless Attention-Masked Mean-Pooling DualHeadEdgeEncoder + Multi-Task Loss
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class DualHeadEdgeEncoder(nn.Module):
    \"\"\"Shared WordPiece encoder with branchless Mean-Pooling Notification, Voice, and BIO heads.\"\"\"

    def __init__(self, model_id: str, dropout_prob: float = DEFAULT_DROPOUT) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_id)
        hidden_size = int(self.backbone.config.hidden_size)
        self.dropout = nn.Dropout(dropout_prob)
        self.notif_head = nn.Linear(hidden_size, len(NOTIF_LABEL2ID))
        self.voice_head = nn.Linear(hidden_size, len(VOICE_LABEL2ID))
        self.bio_head = nn.Linear(hidden_size, len(BIO_TAG2ID))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        seq_output = self.dropout(outputs.last_hidden_state)
        mask_expanded = attention_mask.unsqueeze(-1).type_as(seq_output)
        sum_embeddings = (seq_output * mask_expanded).sum(dim=1)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
        pooled_output = self.dropout(sum_embeddings / sum_mask)
        notif_logits = self.notif_head(pooled_output)
        voice_logits = self.voice_head(pooled_output)
        bio_logits = self.bio_head(seq_output)
        return notif_logits, voice_logits, bio_logits


def compute_multitask_loss(
    notif_logits: torch.Tensor,
    voice_logits: torch.Tensor,
    bio_logits: torch.Tensor,
    task_ids: torch.Tensor,
    notif_labels: torch.Tensor,
    voice_labels: torch.Tensor,
    bio_labels: torch.Tensor,
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING,
) -> torch.Tensor:
    \"\"\"Masked multi-task loss with label smoothing on intent heads.\"\"\"
    device = notif_logits.device
    total_loss = torch.tensor(0.0, device=device)

    notif_mask = task_ids == 0
    if notif_mask.any():
        total_loss = total_loss + NOTIF_LOSS_WEIGHT * F.cross_entropy(
            notif_logits[notif_mask],
            notif_labels[notif_mask],
            label_smoothing=label_smoothing,
        )

    voice_mask = task_ids == 1
    if voice_mask.any():
        total_loss = total_loss + VOICE_LOSS_WEIGHT * F.cross_entropy(
            voice_logits[voice_mask],
            voice_labels[voice_mask],
            label_smoothing=label_smoothing,
        )

    bio_loss = F.cross_entropy(
        bio_logits.view(-1, bio_logits.size(-1)),
        bio_labels.view(-1),
        ignore_index=IGNORE_INDEX,
    )
    total_loss = total_loss + BIO_LOSS_WEIGHT * bio_loss
    return total_loss
"""))

    # Cell 4: Fast WordPiece Tokenization + Subword Alignment + Sanity Check
    cells.append(_code_cell("""
# Cell 4: WordPiece Tokenization, Subword -100 Alignment & Zero-[UNK] Sanity Check
from torch.utils.data import Dataset
from transformers import AutoTokenizer


def verify_tokenizer_latin_coverage(tokenizer, model_id: str) -> None:
    probes = [
        "Dear UPI user A/C X3266 debited by 51.00 on date 14Dec26 trf to Pankaj Sehgal",
        "ram ne usko 150 diya",
        "kal raat coffee pe 180 uda diye",
        "nishtha ne 50 return kiye instamart ke",
    ]
    unk_id = tokenizer.unk_token_id
    for text in probes:
        ids = tokenizer.encode(text, add_special_tokens=False)
        unk_count = sum(1 for tid in ids if tid == unk_id)
        assert unk_count == 0, f"[{model_id}] [UNK] found in probe {text!r}: {unk_count}"
    print(f"[{model_id}] Tokenizer sanity check passed (0 [UNK] tokens across EN + Hinglish probes).")


class EdgeDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length: int = 128) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.encodings = tokenizer(
            [s.tokens for s in samples],
            is_split_into_words=True,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors=None,
        )
        self.aligned_bio: list[list[int]] = []
        self.word_ids_list: list[list[int | None]] = []
        for idx, s in enumerate(samples):
            wids = self.encodings.word_ids(batch_index=idx)
            self.word_ids_list.append(wids)
            self.aligned_bio.append(align_word_bio_to_subwords(wids, s.bio_tags))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        is_notif = s.task_type == "notification"
        return {
            "input_ids": torch.tensor(self.encodings["input_ids"][idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.encodings["attention_mask"][idx], dtype=torch.long),
            "task_id": torch.tensor(0 if is_notif else 1, dtype=torch.long),
            "notif_label": torch.tensor(NOTIF_LABEL2ID[s.label] if is_notif else 0, dtype=torch.long),
            "voice_label": torch.tensor(VOICE_LABEL2ID[s.label] if not is_notif else 0, dtype=torch.long),
            "bio_labels": torch.tensor(self.aligned_bio[idx], dtype=torch.long),
        }
"""))

    # Cell 5: Training, OOD Eval, ONNX Opset 17 Export, Dynamic INT8, Parity & Latency
    cells.append(_code_cell("""
# Cell 5: Train, OOD Evaluate, ONNX Opset 17 Export, Dynamic INT8 & CPU Benchmark
import time
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup


def predict_with_torch(model, eval_ds, eval_samples, device, batch_size: int = 64) -> list[dict]:
    model.eval()
    loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False)
    preds: list[dict] = []
    offset = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            n_logits, v_logits, b_logits = model(input_ids, attention_mask)
            n_ids = n_logits.argmax(dim=-1).cpu().tolist()
            v_ids = v_logits.argmax(dim=-1).cpu().tolist()
            b_ids = b_logits.argmax(dim=-1).cpu().tolist()
            for i in range(len(n_ids)):
                s = eval_samples[offset + i]
                wids = eval_ds.word_ids_list[offset + i]
                label = ID2NOTIF_LABEL[n_ids[i]] if s.task_type == "notification" else ID2VOICE_LABEL[v_ids[i]]
                bio_tags = decode_subword_bio_to_word_tags(wids, b_ids[i], len(s.tokens))
                if s.task_type == "notification" and label == "SPAM_PROMO_OTP":
                    bio_tags = ["O"] * len(s.tokens)
                preds.append({
                    "id": s.id,
                    "label": label,
                    "tokens": s.tokens,
                    "bio_tags": bio_tags,
                })
            offset += len(n_ids)
    return preds


def train_export_and_benchmark(
    candidate: dict,
    train_samples,
    eval_samples,
    artifacts_root: Path,
    batch_size: int = 64,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    short_name = candidate["short_name"]
    model_id = candidate["hf_model_id"]
    use_fp16 = bool(candidate["use_fp16"]) and device.type == "cuda"
    lr = float(candidate["learning_rate"])
    epochs = int(candidate["epochs"])
    max_grad_norm = float(candidate["max_grad_norm"])

    print(f"\\n=== Training {candidate['display_name']} ({model_id}) | fp16={use_fp16} | lr={lr} ===")
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    verify_tokenizer_latin_coverage(tokenizer, model_id)

    train_ds = EdgeDataset(train_samples, tokenizer, max_length=128)
    eval_ds = EdgeDataset(eval_samples, tokenizer, max_length=128)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)

    model = DualHeadEdgeEncoder(
        model_id, dropout_prob=float(candidate.get("dropout", DEFAULT_DROPOUT))
    ).to(device)
    label_smoothing = float(candidate.get("label_smoothing", DEFAULT_LABEL_SMOOTHING))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    model_dir = artifacts_root / short_name
    model_dir.mkdir(parents=True, exist_ok=True)
    best_state_path = model_dir / "best_model.pt"
    best_score = -1e9
    best_metrics = {}
    best_preds = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            task_ids = batch["task_id"].to(device, non_blocking=True)
            notif_labels = batch["notif_label"].to(device, non_blocking=True)
            voice_labels = batch["voice_label"].to(device, non_blocking=True)
            bio_labels = batch["bio_labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_fp16):
                n_logits, v_logits, b_logits = model(input_ids, attention_mask)
                loss = compute_multitask_loss(
                    n_logits, v_logits, b_logits,
                    task_ids, notif_labels, voice_labels, bio_labels,
                    label_smoothing=label_smoothing,
                )

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at {short_name} epoch {epoch} step {step}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

        eval_preds = predict_with_torch(model, eval_ds, eval_samples, device)
        metrics = evaluate_predictions(eval_samples, eval_preds)
        comp = compute_composite_score(metrics)
        avg_loss = running_loss / max(1, len(train_loader))
        print(
            f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | "
            f"notif_f1={metrics['notification_macro_f1']:.4f} | "
            f"spam_fpr={metrics['notification_spam_fpr']:.4f} | "
            f"voice_f1={metrics['voice_macro_f1']:.4f} | "
            f"amt_em={metrics['amount_exact_match']:.4f} | "
            f"merch_f1={metrics['merchant_entity_f1']:.4f} | "
            f"composite={comp:.4f}"
        )
        if comp > best_score:
            best_score = comp
            best_metrics = metrics
            best_preds = eval_preds
            torch.save(model.state_dict(), best_state_path)

    # Load best checkpoint on CPU for clean ONNX opset 17 export
    model.load_state_dict(torch.load(best_state_path, map_location="cpu"))
    model.to("cpu").eval()

    fp32_onnx_path = model_dir / "model_fp32.onnx"
    int8_onnx_path = model_dir / "model_int8.onnx"

    dummy_ids = torch.ones((2, 128), dtype=torch.long)
    dummy_mask = torch.ones((2, 128), dtype=torch.long)
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask),
        str(fp32_onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["notif_logits", "voice_logits", "bio_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "notif_logits": {0: "batch"},
            "voice_logits": {0: "batch"},
            "bio_logits": {0: "batch", 1: "seq"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnx
    onnx_model = onnx.load(str(fp32_onnx_path))
    graph_nodes = [
        {
            "name": n.name,
            "op_type": n.op_type,
            "inputs": list(n.input),
            "outputs": list(n.output),
        }
        for n in onnx_model.graph.node
    ]
    head_nodes_to_exclude = identify_head_node_names_from_io(
        graph_nodes,
        target_outputs=("notif_logits", "voice_logits", "bio_logits"),
    )
    print(f"[{short_name}] Selective INT8 excluding FP32 head nodes: {head_nodes_to_exclude}")

    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_onnx_path),
        weight_type=QuantType.QUInt8,
        nodes_to_exclude=head_nodes_to_exclude,
    )

    fp32_mb = round(fp32_onnx_path.stat().st_size / (1024 * 1024), 2)
    int8_mb = round(int8_onnx_path.stat().st_size / (1024 * 1024), 2)

    # PyTorch vs INT8 ONNX parity + dynamic batch_size=1 AND batch_size=8 check
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    ort_sess = ort.InferenceSession(
        str(int8_onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    for test_bs in (1, 8):
        test_ids = np.ones((test_bs, 64), dtype=np.int64)
        test_mask = np.ones((test_bs, 64), dtype=np.int64)
        out_n, out_v, out_b = ort_sess.run(None, {"input_ids": test_ids, "attention_mask": test_mask})
        assert out_n.shape == (test_bs, len(NOTIF_LABEL2ID)), f"Bad notif shape {out_n.shape}"
        assert out_v.shape == (test_bs, len(VOICE_LABEL2ID)), f"Bad voice shape {out_v.shape}"
        assert out_b.shape == (test_bs, 64, len(BIO_TAG2ID)), f"Bad bio shape {out_b.shape}"
    print(f"[{short_name}] Verified INT8 ONNX dynamic batch_size=1 and batch_size=8 cleanly.")

    n_agree = 0
    v_agree = 0
    b_agree = 0
    b_total = 0
    latencies_ms: list[float] = []

    for idx in range(min(100, len(eval_ds))):
        item = eval_ds[idx]
        ids_np = item["input_ids"].unsqueeze(0).numpy()
        mask_np = item["attention_mask"].unsqueeze(0).numpy()
        with torch.no_grad():
            t_n, t_v, t_b = model(item["input_ids"].unsqueeze(0), item["attention_mask"].unsqueeze(0))
        t0 = time.perf_counter()
        o_n, o_v, o_b = ort_sess.run(None, {"input_ids": ids_np, "attention_mask": mask_np})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        n_agree += int(int(t_n.argmax(-1).item()) == int(np.argmax(o_n, axis=-1)[0]))
        v_agree += int(int(t_v.argmax(-1).item()) == int(np.argmax(o_v, axis=-1)[0]))
        t_b_ids = t_b.argmax(-1).squeeze(0).numpy()
        o_b_ids = np.argmax(o_b, axis=-1).squeeze(0)
        valid_mask = mask_np.squeeze(0) == 1
        b_agree += int((t_b_ids[valid_mask] == o_b_ids[valid_mask]).sum())
        b_total += int(valid_mask.sum())

    p50_ms = round(float(np.percentile(latencies_ms, 50)), 2)
    p95_ms = round(float(np.percentile(latencies_ms, 95)), 2)

    tokenizer.save_pretrained(str(model_dir))
    (model_dir / "label_map.json").write_text(
        json.dumps(export_label_map(), indent=2), encoding="utf-8"
    )

    return {
        "short_name": short_name,
        "display_name": candidate["display_name"],
        "hf_model_id": model_id,
        "use_fp16": use_fp16,
        "fp32_mb": fp32_mb,
        "int8_mb": int8_mb,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "onnx_notif_agreement": round(n_agree / 100.0, 4),
        "onnx_voice_agreement": round(v_agree / 100.0, 4),
        "onnx_bio_agreement": round(b_agree / max(1, b_total), 4),
        "composite_score": best_score,
        "metrics": best_metrics,
        "model_dir": str(model_dir),
        "preds": best_preds,
    }
"""))

    # Cell 6: Head-to-Head Runner (FAST_TOP2_ONLY toggle)
    cells.append(_code_cell("""
# Cell 6: Run WordPiece Candidates Head-to-Head (FAST_TOP2_ONLY = True runs MiniLM-L12 & MiniLM-L6-v2)
import gc

FAST_TOP2_ONLY = True  # Set False to include MobileBERT & ELECTRA-Small
selected_candidates = (
    [c for c in MODEL_CANDIDATES if c["short_name"] in FAST_TOP2_SHORT_NAMES]
    if FAST_TOP2_ONLY
    else MODEL_CANDIDATES
)

ARTIFACTS_DIR = WORK_ROOT / "v2_artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
EVAL_OUT_DIR = V2_DIR / "eval"
EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)

head_to_head_results: list[dict] = []
best_preds_by_model: dict[str, list[dict]] = {}

for cand in selected_candidates:
    res = train_export_and_benchmark(
        candidate=cand,
        train_samples=train_samples,
        eval_samples=eval_samples,
        artifacts_root=ARTIFACTS_DIR,
    )
    preds = res.pop("preds")
    best_preds_by_model[cand["short_name"]] = preds
    pred_path = EVAL_OUT_DIR / f"preds_{cand['short_name']}.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for row in preds:
            f.write(json.dumps(row, ensure_ascii=False) + "\\n")
    head_to_head_results.append(res)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

results_payload = {
    "eval_count": len(eval_samples),
    "languages": list(LANGUAGES),
    "fast_top2_only": FAST_TOP2_ONLY,
    "models": head_to_head_results,
}
results_json_path = EVAL_OUT_DIR / "kaggle_head_to_head_results.json"
results_json_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
print("Saved head-to-head results to:", results_json_path)
"""))

    # Cell 7: External GPT-2 Baseline
    cells.append(_code_cell("""
# Cell 7: External Baseline — rawsun00001/banking-sms-json-parser-v8 (81.9M GPT-2)
from transformers import AutoModelForCausalLM, AutoTokenizer

external_gpt2_summary = {"model_id": EXTERNAL_GPT2_BASELINE_ID, "status": "skipped"}
try:
    en_notifs = [s for s in eval_samples if s.task_type == "notification" and s.language == "en"][:100]
    gpt2_tok = AutoTokenizer.from_pretrained(EXTERNAL_GPT2_BASELINE_ID)
    gpt2_mod = AutoModelForCausalLM.from_pretrained(EXTERNAL_GPT2_BASELINE_ID).to(
        "cuda" if torch.cuda.is_available() else "cpu"
    ).eval()

    valid_json_count = 0
    for s in en_notifs:
        inputs = gpt2_tok(s.text, return_tensors="pt", truncation=True, max_length=128).to(gpt2_mod.device)
        with torch.no_grad():
            out_ids = gpt2_mod.generate(**inputs, max_new_tokens=64, pad_token_id=gpt2_tok.eos_token_id)
        decoded = gpt2_tok.decode(out_ids[0], skip_special_tokens=True)
        if "{" in decoded and "}" in decoded:
            try:
                snippet = decoded[decoded.index("{") : decoded.rindex("}") + 1]
                json.loads(snippet)
                valid_json_count += 1
            except Exception:
                pass
    external_gpt2_summary = {
        "model_id": EXTERNAL_GPT2_BASELINE_ID,
        "status": "ok",
        "evaluated_en_notifs": len(en_notifs),
        "valid_json_rate": round(valid_json_count / max(1, len(en_notifs)), 4),
    }
    del gpt2_mod, gpt2_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
except Exception as exc:
    external_gpt2_summary = {"model_id": EXTERNAL_GPT2_BASELINE_ID, "status": f"error: {exc}"}

print("External GPT-2 baseline:", json.dumps(external_gpt2_summary, indent=2))
results_payload["external_gpt2_baseline"] = external_gpt2_summary
results_json_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
"""))

    # Cell 8: Auto-Select Winner (<45 MB INT8) + Diagnostics + Leaderboard + HF Push
    cells.append(_code_cell("""
# Cell 8: Auto-Select <45 MB INT8 Winner, Print Diagnostics & Leaderboard, Push to HuggingFace
from sklearn.metrics import classification_report, confusion_matrix

eligible = [r for r in head_to_head_results if r["int8_mb"] < MAX_INT8_MODEL_MB]
if not eligible:
    raise RuntimeError(f"No candidate under {MAX_INT8_MODEL_MB} MB INT8 budget!")

winner = max(eligible, key=lambda r: r["composite_score"])
print("\\n=== KAGGLE T4 HEAD-TO-HEAD LEADERBOARD ===")
print("| Model | INT8 MB | P50 ms | Notif F1 | Spam FPR | Voice F1 | Amt EM | Merch F1 | Composite |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for r in sorted(head_to_head_results, key=lambda x: x["composite_score"], reverse=True):
    m = r["metrics"]
    star = " (WINNER)" if r["short_name"] == winner["short_name"] else ""
    print(
        f"| {r['display_name']}{star} | {r['int8_mb']:.2f} | {r['p50_ms']:.2f} | "
        f"{m['notification_macro_f1']:.4f} | {m['notification_spam_fpr']:.4f} | "
        f"{m['voice_macro_f1']:.4f} | {m['amount_exact_match']:.4f} | "
        f"{m['merchant_entity_f1']:.4f} | {r['composite_score']:.4f} |"
    )

winner_preds = best_preds_by_model[winner["short_name"]]
n_true = [s.label for s in eval_samples if s.task_type == "notification"]
n_pred = [p["label"] for s, p in zip(eval_samples, winner_preds) if s.task_type == "notification"]
v_true = [s.label for s in eval_samples if s.task_type == "voice"]
v_pred = [p["label"] for s, p in zip(eval_samples, winner_preds) if s.task_type == "voice"]

print(f"\\n=== WINNER NOTIFICATION DIAGNOSTICS ({winner['display_name']}) ===")
print(classification_report(n_true, n_pred, labels=NOTIFICATION_LABELS, digits=4, zero_division=0))
print("Notification Confusion Matrix (rows=true, cols=pred):", NOTIFICATION_LABELS)
print(confusion_matrix(n_true, n_pred, labels=NOTIFICATION_LABELS))

print(f"\\n=== WINNER VOICE DIAGNOSTICS ({winner['display_name']}) ===")
print(classification_report(v_true, v_pred, labels=VOICE_LABELS, digits=4, zero_division=0))
print("Voice Confusion Matrix (rows=true, cols=pred):", VOICE_LABELS)
print(confusion_matrix(v_true, v_pred, labels=VOICE_LABELS))

winner_dir = Path(winner["model_dir"])
model_card = f\"\"\"---
language:
- en
- hi
tags:
- onnx
- int8
- mobile-nlp
- financial-ner
- expenseflow
---

# {TARGET_HF_REPO}

Winning sub-{MAX_INT8_MODEL_MB:.0f} MB INT8 ONNX Dual-Head + BIO NER encoder for Indian English & Romanized Hinglish financial notifications and voice logs.

- **Selected Backbone**: `{winner['hf_model_id']}` ({winner['display_name']})
- **INT8 ONNX Size**: `{winner['int8_mb']:.2f} MB` (opset 17, `QUInt8`)
- **CPU Latency (P50 / P95)**: `{winner['p50_ms']:.2f} ms` / `{winner['p95_ms']:.2f} ms`
- **OOD Evaluation (`eval_hard.jsonl`, n=1,000)**:
  - Notification Macro-F1: `{winner['metrics']['notification_macro_f1']:.4f}`
  - Spam FPR: `{winner['metrics']['notification_spam_fpr']:.4f}`
  - Voice Macro-F1: `{winner['metrics']['voice_macro_f1']:.4f}`
  - Amount Exact Match: `{winner['metrics']['amount_exact_match']:.4f}`
  - Merchant Entity F1: `{winner['metrics']['merchant_entity_f1']:.4f}`
\"\"\"
(winner_dir / "README.md").write_text(model_card, encoding="utf-8")

if HF_TOKEN:
    from huggingface_hub import HfApi
    api = HfApi(token=HF_TOKEN)
    api.create_repo(repo_id=TARGET_HF_REPO, exist_ok=True)
    for fname in [
        "model_int8.onnx",
        "label_map.json",
        "README.md",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "special_tokens_map.json",
    ]:
        fpath = winner_dir / fname
        if fpath.exists():
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=TARGET_HF_REPO,
            )
    print(f"Pushed winning INT8 ONNX bundle to https://huggingface.co/{TARGET_HF_REPO}")
else:
    print("HF_TOKEN not set; skipping HuggingFace upload. Artifacts saved at:", winner_dir)
"""))

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
        "cells": cells,
    }


def build_notebook(output_path: Path = DEFAULT_NOTEBOOK_PATH) -> Path:
    """Write the generated nbformat v4 notebook to ``output_path`` (UTF-8 no BOM)."""
    nb = build_notebook_dict()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


if __name__ == "__main__":
    out = build_notebook()
    print(f"Generated notebook: {out}")
