# Contributing to `v2-mobile-encoder` (v2.3 Roadmap)

Thank you for helping improve **IndicFin-Edge v2** (`32.27 MB` Selective-INT8 ONNX)!

## Branch & PR Workflow

1. Fork or branch from `main` using a descriptive branch name:
   - `feat/v2.3-real-india-sms-eval`
   - `feat/v2.3-ort-web-wasm-demo`
   - `feat/v2.3-static-qdq-quantization`
2. Keep all root Phase-1 3B files (`src/`, `data/`, `eval/`, `notebooks/`, `tests/`) untouched, and keep `v2-mobile-encoder/data/eval_hard.jsonl` frozen (SHA-256 `0cb557dbeb86d3847dbdf1db6370c9953f742cbf8e95c1e935004d28b9c83123`).
3. Ensure both test suites pass before opening a PR:
   ```powershell
   .\.venv\Scripts\pytest tests -v
   $env:PYTHONPATH="v2-mobile-encoder"; .\.venv\Scripts\pytest v2-mobile-encoder/tests -v
   ```
4. Never commit real PII (10-digit phone numbers, PAN, Aadhaar, real bank account numbers) or API keys/tokens.

## Completed v2.2 Tracks (Shipped!)

- [x] **Track 1 — English Voice `LENT` vs `BORROWED`**: Fixed via `166` compositional train families + 50/50 task rebalance + `VOICE_LOSS_WEIGHT=1.4` (English Voice F1 jumped from `0.5266` → **`0.9629`**, Overall Voice F1 `0.7468` → **`0.9169`**).
- [x] **Track 2 — Voice `SAVINGS` vs `SPLIT_RETURN` & BIO Extraction**: Expanded train diversity + entity-agnostic synthetic train merchants + Selective FP32-head INT8 (`nodes_to_exclude`), lifting Amount EM to **`0.9673`** and Merchant F1 to **`0.8170`**.
- [x] **Track 3 — Notification `EXPENSE` Robustness**: Added mild English notification noise (`debtd`, `dr.`, `trfd`, `acct`, `txn`) while preserving **`0.0000` Spam FPR**.

## Open v2.3 Contributor PR Tracks

### Track 1: Real Anonymized India SMS & UPI Eval Set
- **Goal**: Add a separate `data/eval_real_anonymized.jsonl` (strictly PII-scrubbed: masked `X1234` accounts, zero phone numbers, zero real names) covering live Indian bank SMS, UPI mandate alerts, credit-card EMI notices, and regional Hinglish voice logs.
- **Acceptance**: Zero PII regex hits, 100% Pydantic `EdgeTrainingSample` validation, and benchmarked with `IndicFinEdgeParser`.

### Track 2: ONNX Runtime Web (WASM) Browser Demo
- **Goal**: Add a static `web_demo/` (HTML + JS using `onnxruntime-web` + `tokenizers` WASM) so `model_int8.onnx` (`32.27 MB`) runs 100% client-side in Chrome/Edge with zero server round-trips.
- **Acceptance**: Offline inference in browser matching Python `IndicFinEdgeParser` outputs on all 8 preset examples.

### Track 3: Static QDQ Quantization (`quantize_static`)
- **Goal**: Benchmark static QDQ (`QuantFormat.QDQ`) using a 200-sample stratified calibration reader against current Selective Dynamic `QUInt8` (`32.27 MB`, `50.97 ms` P50) to measure whether INT8 activations further reduce mobile latency without dropping `0.9169` Voice F1 or `0.00%` Spam FPR.
