# IndicFin-Edge v2 (`v2-mobile-encoder`)

A **32.26 MB INT8 ONNX** Dual-Head + BIO NER encoder for **Indian English (`en`)** and **Romanized Hinglish (`hinglish`)** bank SMS, UPI pushes (GPay, PhonePe, Paytm), Quick-Commerce alerts (Zepto, Blinkit, Swiggy, Zomato), spam/loan traps, and single-clause voice logs — **zero PyTorch required at inference**.

- **HuggingFace Model**: [`anish595/indic-fin-edge-v2-onnx`](https://huggingface.co/anish595/indic-fin-edge-v2-onnx) (`32.26 MB` `model_int8.onnx`, opset 17 `QUInt8`)
- **Zero-PyTorch Inference SDK**: `src/indic_fin_edge.py` (`onnxruntime` + Rust `tokenizers` + `numpy` + `pydantic`)
- **Free CPU Gradio Demo**: `hf_space/app.py` (ready to deploy to HuggingFace Spaces)

## Verified v2.1 Kaggle T4 Benchmark (`eval_hard.jsonl`, OOD `n=1,000`)

Evaluated on 1,000 strictly template-disjoint Out-of-Distribution samples (`33` OOD eval families vs `125` compositional train families, `0` text overlap, `0` PII):

| Model | INT8 MB | P50 ms | Notif F1 | Spam FPR | Voice F1 | Amt EM | Merch F1 | Composite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Layer-0/1 Regex Rules | Rules | 0.2 | 0.7081 | 0.1518 | 0.6805 | 0.8074 | 0.4969 | 2.3893 |
| `MiniLM-L6-v2` | 21.84 | 28.88 | 0.8714 | 0.0000 | 0.5800 | 0.9369 | 0.6651 | 3.0534 |
| **`MiniLM-L12` (Winner)** | **32.26** | **55.82** | **0.9184** | **0.0000** | **0.7468** | **0.9583** | **0.7734** | **3.3969** |

![Head-to-Head OOD Benchmark](assets/v2_head_to_head_benchmark.png)

### Per-Language Breakdown (`MiniLM-L12`, `32.26 MB` INT8) & ONNX Parity

| Language Split | Count | Notif F1 | Spam FPR | Voice F1 | Amt EM | Merch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hinglish (`hinglish`)** | 459 | **0.9963** | 0.0000 | **0.8607** | **0.9976** | 0.7692 |
| **English (`en`)** | 541 | 0.8693 | 0.0000 | 0.5266 | 0.9229 | **0.7774** |

- **FP32 → INT8 Compression**: `126.94 MB` → `32.26 MB` (`3.93x` smaller), P50 `55.82 ms` / P95 `57.69 ms` on CPU (`CPUExecutionProvider`).
- **PyTorch-vs-INT8-ONNX Agreement**: `95.0%` Notification, `94.0%` Voice, `91.99%` BIO token-level agreement.
- *Footnote on External GPT-2 Baseline*: `rawsun00001/banking-sms-json-parser-v8` (81.9M GPT-2) scored `0.0` `valid_json_rate` on `100` English notifications due to prompt-format mismatch (it expects its own instruction wrapper rather than raw SMS text), so we report this transparently as a format mismatch rather than a comparative win claim.

## 3-Line Python Quickstart (Zero PyTorch)

```powershell
pip install -r requirements-inference.txt
```

```python
from src.indic_fin_edge import IndicFinEdgeParser

parser = IndicFinEdgeParser.from_pretrained("anish595/indic-fin-edge-v2-onnx")
pred = parser.predict_notification("Dear UPI user A/C X3266 debited by 51.00 trf to Pankaj Sehgal")
print(pred.label, pred.amount, pred.merchant, pred.account, f"{pred.latency_ms:.1f}ms")
```

CLI usage:
```powershell
python -m src.indic_fin_edge --mode voice --text "kal raat coffee pe 180 uda diye"
```

## v2.0 → v2.1 Ablation Story (Why OOD Jumped)

1. **v2.0 Diagnosis**: `MiniLM-L12` trained on 39 rigid templates suffered Voice `INCOME` 0/66 collapse, OOD Notif F1 `0.6063` / Voice F1 `0.4172`, and ONNX `batch_size=1` `LayerNorm` freeze.
2. **v2.1 Fixes**: Expanded `src/dataset_generator.py` to **125 compositional train families** (`>= 1,200` Voice `INCOME` rows) while keeping `eval_hard.jsonl`'s 33 OOD families 100% disjoint; upgraded `DualHeadEdgeEncoder` to **Attention-Masked Mean Pooling + Dropout(0.2) + `label_smoothing=0.05`**; exported with `dynamo=False` (`opset_version=17`) and verified both `batch_size=1` and `batch_size=8` ONNX inference.

## Honest Known Limitations (v2.2 Contributor Targets)

- **English Voice Generalization (`0.5266` EN Voice F1 vs `0.8607` Hinglish Voice F1)**: Unseen OOD English phrasings (`"spotted Rohan 500"`, `"stashed 2000 away"`) cause `LENT -> BORROWED` (`25/53`) and `SAVINGS -> SPLIT_RETURN` (`22/48`) confusions.
- **Conservative Notification `EXPENSE -> SPAM_PROMO_OTP` (`28/224`)**: Zero-FPR bias occasionally routes abbreviated/typo OOD expense SMS (`"debtd 120 to..."`) to `SPAM_PROMO_OTP`.

See [CONTRIBUTING_TASKS.md](CONTRIBUTING_TASKS.md) for ready-to-pick v2.2 PR tracks, and `hf_space/` to deploy the Free CPU Gradio Space.

## v2.2 (Solo Launch Edition) & Cloud LLM Boss Benchmark

`v2.2` upgrades training and quantization while keeping `data/eval_hard.jsonl` **byte-for-byte frozen** (SHA-256 `0cb557dbeb86d3847dbdf1db6370c9953f742cbf8e95c1e935004d28b9c83123`, enforced by `--train-only` in `src/dataset_generator.py`):
- **50/50 Notification/Voice Rebalance & 166 Compositional Train Families**: Strong English directional `LENT` vs `BORROWED` and `SAVINGS` vs `SPLIT_RETURN` contrast, synthetic entity-agnostic train merchants, and mild English notification noise.
- **Selective INT8 Quantization (`nodes_to_exclude`) + `1.4x` Voice Loss Weight**: Keeps the backbone INT8 (~32.3 MB) while excluding the 3 tiny linear output heads (`notif_logits`, `voice_logits`, `bio_logits`) in FP32 for higher BIO parity.
- **Zero-Dependency Cloud LLM Boss Benchmark (`src/benchmark_llms.py`)**: Compares Gemini Flash / Groq Llama-3 against our 32 MB offline ONNX model on frozen `eval_hard.jsonl`:
  ```powershell
  # Dry-run offline smoke test (no API key needed)
  python -m src.benchmark_llms --provider gemini --limit 20 --dry-run

  # Live benchmark (reads GEMINI_API_KEY / GROQ_API_KEY from env)
  python -m src.benchmark_llms --provider gemini --limit 200
  python -m src.compare_benchmarks
  ```
