# Contributing to `v2-mobile-encoder`

Thank you for helping improve the open-source Multilingual Dual-Head Edge Financial Parser!

## Branch & PR Workflow

1. Fork or branch from `main` using a descriptive branch name:
   - `feat/adversarial-eval-<topic>`
   - `analysis/confusion-matrix-<model>`
   - `bench/quantization-<backbone>`
2. Keep all root Phase-1 3B files (`src/`, `data/`, `eval/`, `notebooks/`, `tests/`) untouched.
3. Ensure both test suites pass before opening a PR:
   ```bash
   pytest -v
   cd v2-mobile-encoder && pytest -v
   ```
4. Never commit real PII (10-digit phone numbers, PAN, Aadhaar, real bank account numbers) or API keys/tokens.

## Contributor Task Tracks

### 1. Adversarial Eval Expansion (`data/adversarial_contrib_template.jsonl`)
- Inspect `v2-mobile-encoder/data/adversarial_contrib_template.jsonl` for the exact JSONL schema.
- Add hard edge cases:
  - Regional bank SMS templates (Canara, Union Bank, Federal, South Indian Bank).
  - Hinglish/Devanagari code-switched voice clauses (`ne`/`ko`/`se` directional grammar).
  - Subtle credit/BNPL traps, UPI collect requests, and failed mandate alerts.
- Validate every new row with `EdgeTrainingSample` and verify zero overlap with `train.jsonl`.

### 2. Confusion-Matrix Error Analysis
- Run `src/evaluator.py` on model predictions and break down per-class and per-language (`en`, `hinglish`, `hi_deva`) error modes.
- Focus on:
  - `SPAM_PROMO_OTP` false positives (`EXPENSE`/`INCOME` predictions on promos).
  - `BILL_OR_ORDER_ALERT` vs `EXPENSE` boundary cases.
  - Multi-word merchant span truncation in BIO decoding.

### 3. Backbone & INT8 Quantization Benchmarking (Phase 2)
- Benchmark `MiniLM-L6`, `MobileBERT`, `IndicBERT v1`, and Vocab-Pruned `multilingual-MiniLM-L12` on Kaggle Dual-T4.
- Report:
  - Notification Macro-F1, Spam FPR, Voice Macro-F1, Amount Exact Match, Merchant Entity F1.
  - Model size on disk (`FP32` vs `INT8` ONNX, target `< 50 MB`).
  - Median CPU inference latency on mobile/x86.
