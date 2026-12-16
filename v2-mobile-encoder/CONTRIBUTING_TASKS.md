# Contributing to `v2-mobile-encoder`

Thank you for helping improve the open-source Latin-Script (`en` + `hinglish`) Dual-Head Edge Financial Parser!

## Branch & PR Workflow

1. Fork or branch from `main` using a descriptive branch name:
   - `feat/adversarial-eval-<topic>`
   - `analysis/confusion-matrix-<model>`
   - `bench/quantization-<backbone>`
2. Keep all root Phase-1 3B files (`src/`, `data/`, `eval/`, `notebooks/`, `tests/`) untouched.
3. Ensure both test suites pass before opening a PR:
   ```powershell
   .\.venv\Scripts\pytest tests -v
   $env:PYTHONPATH="v2-mobile-encoder"; .\.venv\Scripts\pytest v2-mobile-encoder/tests -v
   ```
4. Never commit real PII (10-digit phone numbers, PAN, Aadhaar, real bank account numbers) or API keys/tokens.

## Contributor Task Tracks

### 1. Adversarial Eval Expansion (`data/adversarial_contrib_template.jsonl`)
- Inspect `v2-mobile-encoder/data/adversarial_contrib_template.jsonl` for the exact JSONL schema (`language` strictly `"en"` or `"hinglish"`).
- Add hard edge cases:
  - Regional bank SMS templates (Canara, Union Bank, Federal, South Indian Bank, Jupiter, Slice, Fi Money, IDFC FIRST).
  - Romanized Hinglish code-switched voice clauses (`ne`/`ko`/`se` directional grammar, slang, typos).
  - Subtle credit/BNPL traps, UPI collect requests, and failed mandate alerts.
- Validate every new row with `EdgeTrainingSample` and verify zero overlap with `train.jsonl`.

### 2. Confusion-Matrix Error Analysis
- Run `src/evaluator.py` on model predictions and break down per-class and per-language (`en`, `hinglish`) error modes.
- Focus on:
  - `SPAM_PROMO_OTP` false positives (`EXPENSE`/`INCOME` predictions on disguised Hinglish/English promos).
  - `BILL_OR_ORDER_ALERT` vs `EXPENSE` boundary cases (e.g. `"Jio recharge 299"`).
  - Multi-word merchant span truncation in BIO decoding.

### 3. Backbone & INT8 Quantization Benchmarking (Phase 2)
- Benchmark the 4 WordPiece candidates on Kaggle T4 via `notebooks/train_eval_v2_mobile_encoder.ipynb`:
  - `ELECTRA-Small` (`google/electra-small-discriminator`)
  - `MiniLM-L6-v2` (`sentence-transformers/all-MiniLM-L6-v2`)
  - `MobileBERT` (`google/mobilebert-uncased`, strictly FP32)
  - `MiniLM-L12` (`microsoft/MiniLM-L12-H384-uncased`)
- Report:
  - Notification Macro-F1, Spam FPR, Voice Macro-F1, Amount Exact Match, Merchant Entity F1, and Composite Score.
  - Model size on disk (`FP32` vs `INT8` ONNX, target `< 45 MB`).
  - CPU P50/P95 inference latency (`CPUExecutionProvider`).
