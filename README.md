# ExpenseFlow SLM Fine-Tune (`Qwen2.5-3B-Instruct` QLoRA + GGUF)

[![CI](https://github.com/anishpandey595/expenseflow-slm-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/anishpandey595/expenseflow-slm-finetune/actions/workflows/ci.yml)
[![HuggingFace Model](https://img.shields.io/badge/HuggingFace-anish595%2Fexpenseflow--qwen2.5--3b-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/anish595/expenseflow-qwen2.5-3b-upi-hinglish)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Unsloth QLoRA](https://img.shields.io/badge/Unsloth-QLoRA%204--bit-10B981?style=flat-square)
![GGUF q4_k_m](https://img.shields.io/badge/Quantization-GGUF%20q4__k__m-F59E0B?style=flat-square)

Reproducible Small Language Model (SLM) fine-tuning, strict JSON schema validation, and benchmarking pipeline for **ExpenseFlow AI**. Converts noisy Indian Bank/UPI SMS (HDFC, SBI, ICICI, Axis, Kotak, Paytm, PhonePe, GPay) and Hinglish voice transcripts into strict validated JSON while rejecting OTPs, promotional catalog ads, and balance alerts with zero cloud API cost.

---

## Architecture Flow

```mermaid
flowchart LR
    A["Synthetic PII-Free Generator<br/>src/dataset_generator.py"] --> B["1,200 Train / 200 Hard Eval<br/>data/{train,eval}.jsonl"]
    B --> C["Kaggle T4 Unsloth QLoRA (4-bit)<br/>notebooks/train_qwen25_3b_unsloth_t4.ipynb"]
    C --> D["LoRA + q4_k_m GGUF<br/>anish595/expenseflow-qwen2.5-3b-upi-hinglish"]
    C --> E["eval/finetuned_qwen25_3b_preds.jsonl"]
    E --> F["Evaluator & Benchmark Harness<br/>src/evaluator.py + src/benchmark_harness.py"]
    F --> G["assets/benchmark_comparison.png"]
```

---

## Strict Output Schema (`src/schema.py`)

Every model output is parsed, repaired (markdown fences, trailing commas, Indian comma-formatted amounts like `Rs. 1,249.50`), and validated against `ExpenseExtraction` (Pydantic v2):

```json
{
  "is_transaction": true,
  "type": "debit",
  "amount": 450.0,
  "currency": "INR",
  "merchant": "Zomato",
  "category": "Food",
  "payment_mode": "UPI",
  "account_hint": "XX1042",
  "confidence": 0.96
}
```

- `type`: `debit | credit | refund | ignore`
- `category`: `Food | Groceries | Transport | Shopping | Bills | Entertainment | Health | Education | Transfer | Salary | Refund | Other | null`
- `payment_mode`: `UPI | Card | NetBanking | Wallet | Cash | BankTransfer | Unknown | null`
- **Trap Rejection**: OTPs, quick-commerce promo notifications (`@ Rs. 69`), pre-approved loan offers, balance alerts, and failed transactions must return `is_transaction: false, type: "ignore", amount: null`.

---

## Dataset Breakdown (`data/train.jsonl` & `data/eval.jsonl`)

| Split | Samples | Overlap | PII / Secrets | Key Coverage |
| :--- | :---: | :---: | :---: | :--- |
| **`data/train.jsonl`** | **1,200** | 0 | 0 | Indian Bank Debits (HDFC/SBI/ICICI/Axis/Kotak), UPI VPA, Salary/P2P Credits, Refunds, Hinglish Voice Logs, OTP/Promo/Balance `ignore` Traps |
| **`data/eval.jsonl`** | **200** | 0 | 0 | Unseen local merchants (`Sharma Kirana Store`, `Wellness Forever`, `Gupta Sweets`), noisy Hinglish, comma-decimal amounts, truncated/malformed SMS, hard `ignore` traps |

---

## 3-Step Kaggle T4 Training & HuggingFace Export Guide

1. **Open Notebook on Kaggle**: Upload [`notebooks/train_qwen25_3b_unsloth_t4.ipynb`](notebooks/train_qwen25_3b_unsloth_t4.ipynb) to Kaggle, set **Accelerator = GPU T4 x2** (or **GPU T4**, 15 GB VRAM), and enable **Internet = ON**.
2. **Add HuggingFace Secret**: In Kaggle **Add-ons -> Secrets**, add `HF_TOKEN` with a HuggingFace **Write** token.
3. **Run All Cells**: The notebook clones this repo, fine-tunes `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` (`r=16, lora_alpha=16`, 2 epochs), evaluates all 200 held-out samples to `eval/finetuned_qwen25_3b_preds.jsonl`, and pushes both the **LoRA adapter** and **`q4_k_m` GGUF** to [`anish595/expenseflow-qwen2.5-3b-upi-hinglish`](https://huggingface.co/anish595/expenseflow-qwen2.5-3b-upi-hinglish).

---

## Benchmark Results (`n = 200` Hard Held-Out Eval)

| Model | JSON Validity | Exact Match | Amount Acc. | Merchant F1 | Category F1 | Trap Rejection | P50 Latency | Cost / 10K Parses |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Regex Baseline** (`--baseline-only`) | 100.0% | 16.5% | 86.0% | 46.11% | 37.76% | 100.0% (20/20) | 0.12 ms | $0.00 |
| **Qwen2.5-3B QLoRA (`q4_k_m` GGUF)** | **100.0%** | **78.0%** (+61.5 pp) | **97.0%** (+11.0 pp) | **85.83%** (+39.72 pp) | **79.54%** (+41.78 pp) | 70.0% (14/20) | 5,538.4 ms *(T4 `generate()`)* | $0.00 |
| **Gemini Flash (BYOK)** | *Run `--with-gemini`* | — | — | — | — | — | — | ~$0.66 |
| **Groq Llama 8B (BYOK)** | *Run `--with-groq`* | — | — | — | — | — | — | ~$0.22 |

> **Engineering Takeaway:** Fine-tuning `Qwen2.5-3B-Instruct` lifts Exact-Match Accuracy from **16.5% -> 78.0% (+61.5 pp)** and Merchant F1 from **46.11% -> 85.83% (+39.72 pp)** on unseen local shops & Hinglish voice transcripts, while deterministic regex rules retain **100.0%** OTP/promo trap rejection at **0.12 ms** — validating ExpenseFlow's hybrid **deterministic-first + SLM escalation** architecture.

![Benchmark Comparison](assets/benchmark_comparison.png)

---

## Live HuggingFace Model & Ollama / llama.cpp Quickstart

Published at [`anish595/expenseflow-qwen2.5-3b-upi-hinglish`](https://huggingface.co/anish595/expenseflow-qwen2.5-3b-upi-hinglish) (`adapter_model.safetensors` 120 MB, `Qwen2.5-3B-Instruct.Q4_K_M.gguf` 1.93 GB, `tokenizer.json`, `config.json`, and Ollama `Modelfile`).

```bash
# Run directly with Ollama using the published HF GGUF + Modelfile
ollama run hf.co/anish595/expenseflow-qwen2.5-3b-upi-hinglish

# Or run with llama.cpp
llama-cli -hf anish595/expenseflow-qwen2.5-3b-upi-hinglish:Q4_K_M \
  -p "kal raat zomato pe 450 uda diye gpay se"
```

---

## Quickstart (Local CPU-Only)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Regenerate deterministic datasets (1,200 train / 200 eval)
python -m src.dataset_generator

# 2. Run deterministic baseline benchmark & generate chart
python -m src.benchmark_harness --baseline-only

# 3. Plug in Kaggle T4 predictions (+ optional BYOK Gemini/Groq)
python -m src.benchmark_harness --finetuned-preds eval/finetuned_qwen25_3b_preds.jsonl

# 4. Run full test suite (155+ tests)
pytest -v
```

> Note: Local `requirements.txt` is 100% CPU-safe (`pydantic`, `httpx`, `matplotlib`, `pytest`). Heavy GPU packages (`torch`, `unsloth`, `bitsandbytes`, `trl`, `peft`) live strictly inside the Kaggle T4 notebook.
