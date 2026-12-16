# Contributing to `v2-mobile-encoder` (v2.2 Roadmap)

Thank you for helping improve **IndicFin-Edge v2** (`32.26 MB` INT8 ONNX)!

## Branch & PR Workflow

1. Fork or branch from `main` using a descriptive branch name:
   - `feat/v2.2-english-voice-lent-borrowed`
   - `feat/v2.2-savings-vs-split`
   - `feat/v2.2-notif-expense-vs-spam`
2. Keep all root Phase-1 3B files (`src/`, `data/`, `eval/`, `notebooks/`, `tests/`) untouched.
3. Ensure both test suites pass before opening a PR:
   ```powershell
   .\.venv\Scripts\pytest tests -v
   $env:PYTHONPATH="v2-mobile-encoder"; .\.venv\Scripts\pytest v2-mobile-encoder/tests -v
   ```
4. Never commit real PII (10-digit phone numbers, PAN, Aadhaar, real bank account numbers) or API keys/tokens.

## High-Impact v2.2 Contributor PR Tracks (From Real v2.1 Confusion Matrices)

Our verified v2.1 Kaggle T4 `MiniLM-L12` evaluation (`eval_hard.jsonl`, `n=1,000`) achieved **0.9963 Hinglish Notif F1** and **0.8607 Hinglish Voice F1**, while pinpointing **3 exact error pockets** (especially **English Voice F1 = 0.5266**):

### Track 1 (#1 Priority): English Voice `LENT` vs `BORROWED` (`25/53` misclassified)
- **Diagnostic Evidence**: On OOD English voice clauses, `25/53` `LENT` samples were predicted as `BORROWED`, pulling English Voice F1 down to `0.5266`.
- **Root Cause**: Unseen directional idioms (`"spotted Rohan 500 until payday"`, `"fronted 300 to..."`) lack explicit `"lent"`/`"borrowed"` keywords.
- **PR Goal**: Add 10+ directional English `LENT` and `BORROWED` train template families in `src/dataset_generator.py` (keeping `eval_hard.jsonl` strictly disjoint), re-run Kaggle T4, and raise English Voice F1 from `0.5266` toward `>= 0.75`.

### Track 2: Voice `SAVINGS` vs `SPLIT_RETURN` (`22/48` misclassified)
- **Diagnostic Evidence**: `22/48` `SAVINGS` voice samples were predicted as `SPLIT_RETURN`.
- **Root Cause**: Unseen English/Hinglish savings phrasings (`"stashed 2000 away in emergency fund"`, `"emergency fund me side rakhe"`) overlap syntactically with short transfer/return clauses.
- **PR Goal**: Expand `train_voice_sav_*` families with diverse savings destinations (`mutual fund`, `PPF`, `NPS`, `emergency fund`, `gold ETF`, `bachat khata`) and verify `train_families.isdisjoint(eval_families)`.

### Track 3: Conservative Notification `EXPENSE -> SPAM_PROMO_OTP` (`28/224` misclassified)
- **Diagnostic Evidence**: `MiniLM-L12` achieved `0.0000` Spam FPR (`0` false alarms), but routed `28/224` genuine OOD `EXPENSE` notifications (mainly abbreviated/typo bank SMS like `"debtd 120 to..."`) into `SPAM_PROMO_OTP`.
- **Root Cause**: Adversarial abbreviated/typo debit SMS look unfamiliar compared to clean bank templates, triggering the conservative `SPAM_PROMO_OTP` fallback.
- **PR Goal**: Add realistic abbreviated/typo debit SMS templates (`debtd`, `dr.`, `trfd`, `acct`, `txn`) into `train_notif_exp_*` while maintaining `0.0000` Spam FPR.
