# ExpenseFlow v2 Mobile Encoder (`v2-mobile-encoder`)

Phase 1 + Phase 2 pipeline for a **sub-45 MB Latin-Script Dual-Head Edge Financial Parser** supporting **Indian English (`en`)** and **Romanized Hinglish (`hinglish`)** across Indian Bank SMS, UPI pushes (GPay, PhonePe, Paytm), Quick-Commerce pushes (Zepto, Blinkit, Swiggy, Zomato), Bill/Order alerts, Adversarial Spam/Scam/OTP traps, and single-clause Voice logs.

> **Why Latin-Script Only (`en` + `hinglish`)?** Locking to Latin script eliminates Devanagari `[UNK]` token waste on sub-35 MB WordPiece backbones, dedicating 100% of embedding capacity to Indian English + Romanized Hinglish code-mixed SMS, pushes, and voice slang.

## Architecture (Dual-Head Option 3)

Instead of running a 3B parameter generative LLM on-device for simple classification + entity extraction, `v2-mobile-encoder` pairs a lightweight shared WordPiece encoder backbone with three task-specific heads:

```text
Input Text (EN / Romanized Hinglish) + task_type
        │
        ▼
Shared WordPiece Encoder Backbone (< 45 MB INT8 ONNX)
        ├──► Notification Head (4 classes: EXPENSE, INCOME, BILL_OR_ORDER_ALERT, SPAM_PROMO_OTP)
        ├──► Voice Head        (6 classes: EXPENSE, INCOME, LENT, BORROWED, SPLIT_RETURN, SAVINGS)
        └──► Shared BIO NER Head (7 tags: O, B-AMT, I-AMT, B-MERCH, I-MERCH, B-ACC, I-ACC)
```

### Safety & Schema Invariants (`src/schema.py`)
- Strict Pydantic v2 `EdgeTrainingSample` validation (`LANGUAGES = ["en", "hinglish"]`).
- `len(tokens) == len(bio_tags)` and valid BIO transitions (`I-X` never starts without preceding `B-X`/`I-X`).
- **Zero-Leakage Spam Invariant**: Any `SPAM_PROMO_OTP` notification MUST have 100% `O` BIO tags (`amount=None`, `merchant=None`, `account=None`).

## Dataset Statistics (`data/train.jsonl` & `data/eval_hard.jsonl`)

Generated deterministically via `src/dataset_generator.py` (`TRAIN_SEED=202601`, `EVAL_SEED=202602`) with **0 exact/normalized text overlap**, **0 template-family overlap** (`125` compositional train template families vs `33` disjoint OOD eval template families), and **0 real PII**:

| Split | Total Rows | Notification | Voice | English (`en`) | Hinglish (`hinglish`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train.jsonl` | 25,000 | 16,090 (64.4%) | 8,910 (35.6%) | 13,696 (54.8%) | 11,304 (45.2%) |
| `eval_hard.jsonl` | 1,000 | 597 (59.7%) | 403 (40.3%) | 541 (54.1%) | 459 (45.9%) |

`eval_hard.jsonl` is a strict **Out-of-Distribution (OOD)** adversarial benchmark featuring unseen fintechs (`Jupiter`, `Slice`, `Fi Money`, `Federal Bank`, `Canara Bank`, `IDFC FIRST`, `Saraswat Bank`), multi-number balance/cashback-first SMS traps, disguised bank-style promo/loan/cart baits, dual-head conflicts (`"Jio recharge 299"`), and conversational Hinglish slang (`"ram ne usko 150 diya"`, `"kal raat coffee pe 180 uda diye"`, `"nishtha ne 50 return kiye instamart ke"`).

## Layer-0/1 Baseline Scorecard (`eval/baseline_v2_metrics.json`)

Evaluated on OOD `data/eval_hard.jsonl` (`n=1,000`) using `src/baseline_rules.py`:

| Metric | Overall | English (`en`) | Hinglish (`hinglish`) |
| --- | ---: | ---: | ---: |
| Notification Macro-F1 | 0.7081 | 0.6721 | 0.7215 |
| Notification Spam FPR | 0.1518 | 0.0000 | 0.4474 |
| Voice Macro-F1 | 0.6805 | 0.6031 | 0.6080 |
| Amount Exact Match | 0.8074 | 0.7409 | 0.8812 |
| Merchant Entity F1 | 0.4969 | 0.4744 | 0.5182 |

On genuine OOD inputs, deterministic regex/keyword rules suffer a `44.74%` Hinglish Spam FPR (`15.18%` overall) and `80.74%` Amount Exact Match (failing multi-number balance/cashback-first traps) — establishing a realistic, uninflated baseline for Phase 2 neural encoder training.

## v2.1 Upgrade (Diagnostic-Driven Fixes)

Our v2.0 Kaggle CPU diagnostic (`MiniLM-L12`) exposed three root causes on strict OOD evaluation:
1. **Voice `INCOME` 0/66 collapse & 39-template memorization** (OOD Notif F1 `0.6063`, Voice F1 `0.4172`): Rigid 39-template training caused the encoder to memorize surface tokens (`"diye" == LENT`, `"se" == SPLIT_RETURN`) and under-predict Voice `INCOME`.
2. **ONNX `batch_size=1` LayerNorm freeze**: Default `torch.onnx.export` froze static batch dims on `LayerNorm`.
3. **Raw `[CLS]` pooling & overconfident cross-entropy**: Hurt generalization on unseen OOD phrasings.

**v2.1 Architectural Fixes (without weakening `eval_hard.jsonl`)**:
- **125 Compositional Train Template Families** (`src/dataset_generator.py`): Broad English + Romanized Hinglish verb/preposition diversity (`paid/spent/ordered/bought/charged/deducted/kat gaye/kharch kiye/mangwaya/liya/diye` across EXPENSE vs LENT), balanced Voice `INCOME` (`>= 1,200` rows), multi-number traps, and `BILL_OR_ORDER_ALERT` vs `SPAM_PROMO_OTP` contrast — keeping `eval_hard.jsonl` (`33` OOD families) 100% disjoint.
- **Attention-Masked Mean Pooling + `Dropout(0.2)` + `label_smoothing=0.05`** (`DualHeadEdgeEncoder` in `notebooks/train_eval_v2_mobile_encoder.ipynb`) with `epochs=3` and `FAST_TOP2_ONLY = True` (defaulting to `MiniLM-L12` + `MiniLM-L6-v2`, with `MobileBERT` & `ELECTRA-Small` toggleable via `FAST_TOP2_ONLY = False`), plus automatic per-class `classification_report` and `confusion_matrix` diagnostics.
- **Legacy TorchScript ONNX Export (`dynamo=False`, `opset_version=17`) + Dynamic Batch Verification**: Verifies `onnxruntime` inference on BOTH `batch_size=1` AND `batch_size=8` before `QUInt8` quantization and HuggingFace upload.

## Phase 2: Kaggle T4 4-Model Head-to-Head & INT8 ONNX Pipeline

`notebooks/train_eval_v2_mobile_encoder.ipynb` (built programmatically via `src/kaggle_notebook_builder.py` from `src/modeling_spec.py`) trains all 4 sub-45 MB WordPiece candidates head-to-head, exports each to ONNX opset 17 + Dynamic INT8 (`QUInt8`), checks PyTorch-vs-ONNX parity + CPU P50/P95 latency, evaluates external GPT-2 baseline `rawsun00001/banking-sms-json-parser-v8`, and pushes the `<45 MB` winner to `anish595/indic-fin-edge-v2-onnx`:

| Candidate | HuggingFace ID | Tokenizer | Precision | LR | Target INT8 MB |
| --- | --- | --- | --- | ---: | ---: |
| `ELECTRA-Small` | `google/electra-small-discriminator` | WordPiece | FP16 | 5e-5 | ~15–20 MB |
| `MiniLM-L6-v2` | `sentence-transformers/all-MiniLM-L6-v2` | WordPiece | FP16 | 4e-5 | ~24–30 MB |
| `MobileBERT` | `google/mobilebert-uncased` | WordPiece | **FP32** (NaN-safe) | 3e-5 | ~26–32 MB |
| `MiniLM-L12` | `microsoft/MiniLM-L12-H384-uncased` | WordPiece | FP16 | 3e-5 | ~34–40 MB |

### 3-Step Kaggle T4 Launch Guide

1. **Upload Notebook**: Upload `v2-mobile-encoder/notebooks/train_eval_v2_mobile_encoder.ipynb` to Kaggle, select **GPU T4 x2** (Cell 1 locks `CUDA_VISIBLE_DEVICES="0"` before `torch` import), and enable **Internet**.
2. **Attach Secret & Run All**: Add your HuggingFace write token as Kaggle Secret `HF_TOKEN` (`Add-ons -> Secrets`), then click **Run All** (~15–25 min for all 4 models + ONNX INT8 + GPT-2 baseline + HF push to `anish595/indic-fin-edge-v2-onnx`).
3. **Sync Results & Render Chart**: Copy `eval/kaggle_head_to_head_results.json` back into `v2-mobile-encoder/eval/` and run:
   ```powershell
   cd v2-mobile-encoder
   ..\.venv\Scripts\python -m src.compare_benchmarks
   ```

## Quickstart (Local Lightweight CPU)

```powershell
# 1. Regenerate deterministic splits (25,000 train / 1,000 eval_hard)
cd v2-mobile-encoder
..\.venv\Scripts\python -m src.dataset_generator

# 2. Run Layer-0/1 baseline evaluation
..\.venv\Scripts\python -m src.evaluator

# 3. Rebuild Kaggle notebook & smoke-test benchmark chart
..\.venv\Scripts\python -m src.kaggle_notebook_builder
..\.venv\Scripts\python -m src.compare_benchmarks --mock-smoke

# 4. Run v2 test suite
$env:PYTHONPATH="."; ..\.venv\Scripts\pytest -v
```
