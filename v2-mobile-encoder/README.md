# ExpenseFlow v2 Mobile Encoder (`v2-mobile-encoder`)

Phase 1 foundation for a **sub-50 MB Multilingual Dual-Head Edge Financial Parser** supporting **English**, **Romanized Hinglish**, and **Hindi Devanagari** across Indian Bank SMS, UPI pushes (GPay, PhonePe, Paytm), Quick-Commerce pushes (Zepto, Blinkit, Swiggy, Zomato), Bill/Order alerts, Adversarial Spam/Scam/OTP traps, and single-clause Voice logs.

## Architecture (Dual-Head Option 3)

Instead of running a 3B parameter generative LLM on-device for simple classification + entity extraction, `v2-mobile-encoder` pairs a lightweight shared multilingual encoder backbone with three task-specific heads:

```text
Input Text (EN / Hinglish / HI-Deva) + task_type
        │
        ▼
Shared Multilingual Encoder Backbone (< 50 MB INT8 ONNX)
        ├──► Notification Head (4 classes: EXPENSE, INCOME, BILL_OR_ORDER_ALERT, SPAM_PROMO_OTP)
        ├──► Voice Head        (6 classes: EXPENSE, INCOME, LENT, BORROWED, SPLIT_RETURN, SAVINGS)
        └──► Shared BIO NER Head (7 tags: O, B-AMT, I-AMT, B-MERCH, I-MERCH, B-ACC, I-ACC)
```

### Safety & Schema Invariants (`src/schema.py`)
- Strict Pydantic v2 `EdgeTrainingSample` validation.
- `len(tokens) == len(bio_tags)` and valid BIO transitions (`I-X` never starts without preceding `B-X`/`I-X`).
- **Zero-Leakage Spam Invariant**: Any `SPAM_PROMO_OTP` notification MUST have 100% `O` BIO tags (`amount=None`, `merchant=None`, `account=None`).

## Dataset Statistics (`data/train.jsonl` & `data/eval_hard.jsonl`)

Generated deterministically via `src/dataset_generator.py` (`TRAIN_SEED=202601`, `EVAL_SEED=202602`) with **0 exact or normalized text overlap** and **0 real PII**:

| Split | Total Rows | Notification | Voice | English (`en`) | Hinglish (`hinglish`) | Hindi (`hi_deva`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train.jsonl` | 25,000 | 15,515 (62.1%) | 9,485 (37.9%) | 11,370 (45.5%) | 8,753 (35.0%) | 4,877 (19.5%) |
| `eval_hard.jsonl` | 1,000 | 628 (62.8%) | 372 (37.2%) | 460 (46.0%) | 346 (34.6%) | 194 (19.4%) |

## BIO Format Examples

**SBI Currency-Less UPI Debit (`notification` -> `EXPENSE`)**
```text
Dear/O UPI/O user/O A/O //O C/O X3266/B-ACC debited/O by/O 51.00/B-AMT on/O date/O 14Dec26/O trf/O to/O Pankaj/B-MERCH Sehgal/I-MERCH Refno/O 634812345678/O
```

**Dual-Head Disambiguation (`"Jio recharge 299"`)**
- `task_type="notification"` -> `BILL_OR_ORDER_ALERT`
- `task_type="voice"` -> `EXPENSE`

**Adversarial Catalog Promo (`notification` -> `SPAM_PROMO_OTP`)**
```text
When/O energy/O dips/O ,/O munch/O on/O this/O Buy/O RiteBite/O Choco/O Berry/O Bar/O (/O 50/O gm/O )/O @/O ₹/O 69/O
```

## Layer-0/1 Baseline Scorecard (`eval/baseline_v2_metrics.json`)

Evaluated on `data/eval_hard.jsonl` (`n=1,000`) using `src/baseline_rules.py`:

| Metric | Overall | English (`en`) | Hinglish (`hinglish`) | Hindi (`hi_deva`) |
| --- | ---: | ---: | ---: | ---: |
| Notification Macro-F1 | 0.9249 | 1.0000 | 0.8521 | 0.8612 |
| Notification Spam FPR | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Voice Macro-F1 | 0.9626 | 0.9245 | 1.0000 | 1.0000 |
| Amount Exact Match | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Merchant Entity F1 | 0.3058 | 0.5400 | 0.0000 | 0.0000 |

Notice how regex/keyword rules drop to `0.0000` Merchant Entity F1 on Hinglish and Hindi Devanagari — motivating Phase 2 neural encoder fine-tuning.

## Quickstart (Local Lightweight CPU)

```powershell
# 1. Regenerate deterministic splits (25,000 train / 1,000 eval_hard)
cd v2-mobile-encoder
..\.venv\Scripts\python -m src.dataset_generator

# 2. Run Layer-0/1 baseline evaluation
..\.venv\Scripts\python -m src.evaluator

# 3. Run v2 test suite
..\.venv\Scripts\pytest -v
```

## Phase 2 Roadmap (Kaggle Dual-T4)

Head-to-head training & INT8 ONNX export (< 50 MB target) on Kaggle Dual-T4:
1. `microsoft/MiniLM-L6-H384-uncased` (English/Hinglish baseline)
2. `google/mobilebert-uncased`
3. `ai4bharat/indic-bert` (`IndicBERT v1`)
4. Vocab-Pruned `microsoft/Multilingual-MiniLM-L12-H384`
