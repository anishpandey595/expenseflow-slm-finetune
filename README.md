# ExpenseFlow SLM Fine-Tune

A reproducible QLoRA fine-tuning, strict Pydantic v2 validation, and benchmarking pipeline for converting noisy Indian Bank/UPI SMS and Hinglish voice transcripts into clean expense JSON using `Qwen2.5-3B-Instruct` (`q4_k_m` GGUF) — published at [anish595/expenseflow-qwen2.5-3b-upi-hinglish](https://huggingface.co/anish595/expenseflow-qwen2.5-3b-upi-hinglish).

![ExpenseFlow AI Context](./assets/expenseflow-showcase-trio.png)

## What It Actually Solves

- **Structured parsing without cloud bills** — Turns messy bank debits and Hinglish logs (e.g. `"kal raat zomato pe 450 uda diye gpay se"`) into validated `ExpenseExtraction` JSON.
- **Hard trap rejection** — Dataset and evaluation harness explicitly include OTPs, quick-commerce promotional alerts, loan offers, and balance updates that must return `type: "ignore"`.
- **Hybrid validation** — Deterministic regex rules retain `100.0%` trap rejection at `0.12 ms`, while fine-tuning lifts Exact Match from `16.5%` to `78.0%` (+61.5 pp) on the 200-sample held-out eval split.

## Benchmark Results (`n = 200` Held-Out Eval)

| Model | JSON Validity | Exact Match | Amount Acc. | Merchant F1 | Category F1 | Trap Rejection | Cost / 10K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Regex Baseline** | 100.0% | 16.5% | 86.0% | 46.11% | 37.76% | 100.0% (20/20) | $0.00 |
| **Qwen2.5-3B QLoRA (`q4_k_m`)** | **100.0%** | **78.0%** | **97.0%** | **85.83%** | **79.54%** | 70.0% (14/20) | $0.00 |

![Benchmark Comparison](./assets/benchmark_comparison.png)

## Run the Published Model

```bash
# Ollama
ollama run hf.co/anish595/expenseflow-qwen2.5-3b-upi-hinglish

# llama.cpp
llama-cli -hf anish595/expenseflow-qwen2.5-3b-upi-hinglish:Q4_K_M \
  -p "kal raat zomato pe 450 uda diye gpay se"
```

## Quickstart (Local CPU-Only)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.dataset_generator
python -m src.benchmark_harness --baseline-only
python -m src.benchmark_harness --finetuned-preds eval/finetuned_qwen25_3b_preds.jsonl
pytest -v
```

Heavy GPU training (`torch`, `unsloth`, `bitsandbytes`, `trl`, `peft`) stays isolated inside `notebooks/train_qwen25_3b_unsloth_t4.ipynb`.

---

<p align="center">
  <sub>Part of <a href="https://github.com/anishpandey595">Anish Kumar Pandey's</a> workshop · Also see:
  <a href="https://github.com/anishpandey595/jimmy-website-chatbot">AskJimmy</a> ·
  <a href="https://github.com/anishpandey595/expenseflow-slm-finetune">ExpenseFlow SLM</a> ·
  <a href="https://github.com/anishpandey595/hybrid-abstention-rag">Hybrid Abstention RAG</a> ·
  <a href="https://github.com/anishpandey595/career-autopilot-jobscraper">Career Autopilot</a> ·
  <a href="https://github.com/anishpandey595/quick-shot">QuickShot</a></sub>
</p>
