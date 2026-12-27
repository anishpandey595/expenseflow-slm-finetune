<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/header-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/header-light.svg" />
  <img alt="ExpenseFlow Edge SLM" src="./assets/header-light.svg" width="100%" />
</picture>

A reproducible dataset, QLoRA fine-tuning, and evaluation pipeline that turns noisy Indian UPI/bank SMS and casual Hinglish voice logs into strict expense JSON—running completely offline on a `1.93 GB` `Qwen2.5-3B` GGUF model published at **[anish595/expenseflow-qwen2.5-3b-upi-hinglish](https://huggingface.co/anish595/expenseflow-qwen2.5-3b-upi-hinglish)**.

![ExpenseFlow AI Context](./assets/expenseflow-showcase-trio.png)

<!-- MP4_SLOT -->
![ExpenseFlow Voice-to-Ledger Demo](./assets/expenseflow-demo.gif)

## What It Extracts in Practice

Input: `"kal raat zomato pe 450 uda diye gpay se"` → Output (`ExpenseExtraction` via `src/schema.py`):

```json
{
  "is_transaction": true,
  "type": "debit",
  "amount": 450.0,
  "currency": "INR",
  "merchant": "Zomato",
  "category": "Food",
  "payment_mode": "UPI",
  "confidence": 0.96
}
```

OTPs, quick-commerce promotional alerts (`"@ Rs. 69"`), and balance checks are explicitly trained and evaluated to return `is_transaction: false, type: "ignore"`.

## How It Works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/arch-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/arch-light.svg" />
  <img alt="ExpenseFlow Edge SLM Pipeline" src="./assets/arch-light.svg" width="100%" />
</picture>

On the 200-sample held-out eval split (unseen local shops, comma-formatted rupee amounts, and hard OTP/promo traps), fine-tuning lifted Exact Match from **16.5% → 78.0%** and Amount Accuracy to **97.0%** at **$0/10K parses**—while deterministic regex rules keep **100% trap rejection at 0.12 ms**, proving why ExpenseFlow pairs deterministic rules first with SLM escalation.

![Benchmark Comparison](./assets/benchmark_comparison.png)

## Quickstart

Run the published model directly with Ollama or `llama.cpp`:

```bash
ollama run hf.co/anish595/expenseflow-qwen2.5-3b-upi-hinglish
```

Or run the CPU-safe dataset generator and benchmark harness locally:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.dataset_generator
python -m src.benchmark_harness --baseline-only
python -m src.benchmark_harness --finetuned-preds eval/finetuned_qwen25_3b_preds.jsonl
```

GPU training (`unsloth`, `bitsandbytes`, `trl`, `peft`) stays isolated in `notebooks/train_qwen25_3b_unsloth_t4.ipynb`.

## Tradeoffs & Current Limits

- **Synthetic PII-free dataset:** All 1,400 train/eval rows are synthetically generated so zero real bank messages or personal data are exposed; unusual regional bank templates outside the main Indian banks may still need extra examples.
- **Regex still beats the 3B model on pure OTP traps:** Use the deterministic trap filter before invoking the SLM in production.

---

<p align="center">
  <sub>Built by <a href="https://github.com/anishpandey595">Anish Kumar Pandey</a> ·
  <a href="https://github.com/anishpandey595/jimmy-website-chatbot">AskJimmy</a> ·
  <a href="https://github.com/anishpandey595/mia-desktop">Mia Desktop</a> ·
  <a href="https://github.com/anishpandey595/hybrid-abstention-rag">Hybrid Abstention RAG</a> ·
  <a href="https://github.com/anishpandey595/expenseflow-slm-finetune">ExpenseFlow SLM</a> ·
  <a href="https://github.com/anishpandey595/career-autopilot-jobscraper">Career Autopilot</a> ·
  <a href="https://github.com/anishpandey595/quick-shot">QuickShot</a></sub>
</p>
