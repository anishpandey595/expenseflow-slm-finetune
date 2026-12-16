# IndicFin-Edge v2 (`v2-mobile-encoder`)

A **32.27 MB Selective-INT8 ONNX** Dual-Head + BIO NER encoder for **Indian English (`en`)** and **Romanized Hinglish (`hinglish`)** bank SMS, UPI pushes (GPay, PhonePe, Paytm), Quick-Commerce alerts (Zepto, Blinkit, Swiggy, Zomato), spam/loan traps, and single-clause voice logs — **zero PyTorch required at inference, $0 API cost, 100% on-device privacy**.

- **HuggingFace Model**: [`anish595/indic-fin-edge-v2-onnx`](https://huggingface.co/anish595/indic-fin-edge-v2-onnx) (`32.27 MB` `model_int8.onnx`, opset 17 Selective `QUInt8` with FP32 linear heads)
- **Free Static WebAssembly Space**: [![HF Static Space](https://img.shields.io/badge/HF%20Static%20Space-WASM%20Offline%20Demo-38BDF8?style=flat-square)](https://huggingface.co/spaces/anish595/indic-fin-edge-v2-demo) (`hf_space_static/` — 100% client-side `onnxruntime-web`, $0 server cost)
- **Zero-PyTorch Inference SDK**: `src/indic_fin_edge.py` (`onnxruntime` + Rust `tokenizers` + `numpy` + `pydantic`)
- **Gradio CPU Demo (Optional)**: `hf_space/app.py`

## 32 MB Offline MiniLM-L12 vs Cloud LLMs vs Layer-0/1 Regex (`eval_hard.jsonl`)

Evaluated on frozen `data/eval_hard.jsonl` (SHA-256 `0cb557dbeb86d3847dbdf1db6370c9953f742cbf8e95c1e935004d28b9c83123`; `33` strictly disjoint OOD template families vs `166` compositional train families, `0` text overlap, `0` PII). Offline models and Regex are evaluated on full `n=1,000`; Cloud LLM rows are evaluated on a deterministic `n=100` stratified OOD subset (`50` Notification + `50` Voice, balanced across `en`/`hinglish` and all classes).

| Model | Size / Runtime | P50 ms | Notif F1 | Spam FPR | Voice F1 | Amt EM | Merch F1 | Composite | Cost / 1M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Layer-0/1 Regex Rules | Rules | 0.2 | 0.7081 | 0.1518 | 0.6805 | 0.8074 | 0.4969 | 2.3893 | $0.00 |
| `MiniLM-L6-v2` (Fast Tier) | 21.84 MB | 25.97 | **0.9317** | **0.0000** | 0.7392 | 0.9200 | 0.7591 | 3.3500 | $0.00 |
| **`MiniLM-L12` (Unified Winner)** | **32.27 MB** | **50.97** | 0.8898 | **0.0000** | 0.9169 | **0.9673** | **0.8170** | **3.5910** | **$0.00** |
| NVIDIA NIM (`qwen/qwen4-35b-a3b`) `(n=100 stratified OOD)` | Cloud API | 1727.01 | 0.8823 | **0.0000** | **0.9205** | 0.9432 | 0.7089 | 3.4549 | $45.00 (₹3,825) |

> **Why Offline `MiniLM-L12` Wins**: Even against a 35B Cloud LLM given fair `max_tokens=512` + JSON mode (`4.0%` JSON fail rate), `32.27 MB` offline `MiniLM-L12` achieves **`+0.1361` higher composite (`3.5910` vs `3.4549`)**, **`+10.81 pp` higher Merchant F1 (`0.8170` vs `0.7089`)**, **`33.9x` lower P50 latency (`50.97 ms` vs `1727.01 ms`; `56.30 ms` vs `6405.93 ms` P95)**, **`0.00%` Spam FPR**, **`₹0` (`$0`) API cost** (vs `₹3,825` / `$45.00` per 1M calls), and **100% on-device privacy**.

![Head-to-Head OOD Benchmark](assets/v2_head_to_head_benchmark.png)

### 2-Tier Edge Model Choice

1. **Unified Dual-Head Tier (`MiniLM-L12`, `32.27 MB` INT8, `50.97 ms` P50)**: Best overall (`3.5910` composite), leading Voice F1 (`0.9169`), Amount EM (`0.9673`), and Merchant F1 (`0.8170`) with `0.00%` Spam FPR.
2. **Ultra-Fast Notification Tier (`MiniLM-L6-v2`, `21.84 MB` INT8, `25.97 ms` P50)**: `2x` faster CPU inference and highest Notification Macro-F1 (`0.9317`, `0.00%` Spam FPR) when only SMS/notification parsing is needed.

### Per-Language Breakdown (`MiniLM-L12`, `32.27 MB` INT8) & Selective INT8 Parity

| Language Split | Count | Notif F1 | Spam FPR | Voice F1 | Amt EM | Merch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **English (`en`)** | 541 | 0.8177 | 0.0000 | **0.9629** | 0.9379 | **0.8770** |
| **Hinglish (`hinglish`)** | 459 | **1.0000** | 0.0000 | 0.8791 | **1.0000** | 0.7515 |

- **FP32 → Selective INT8 Compression**: `126.94 MB` → `32.27 MB` (`3.93x` smaller), P50 `50.97 ms` / P95 `56.30 ms` on CPU (`CPUExecutionProvider`).
- **Selective FP32-Head PyTorch-vs-INT8-ONNX Agreement**:
  - `MiniLM-L12`: `93.0%` Notification, `85.0%` Voice, `91.3%` BIO token-level agreement.
  - `MiniLM-L6-v2`: `94.0%` Notification, `88.0%` Voice, `97.31%` BIO token-level agreement (`86.23 MB` FP32 → `21.84 MB` INT8).
- *Footnote on External GPT-2 Baseline*: `rawsun00001/banking-sms-json-parser-v8` (81.9M GPT-2) scored `0.0` `valid_json_rate` on `100` English notifications due to prompt-format mismatch (it expects its own instruction wrapper rather than raw SMS text), so we report this strictly as a prompt-format footnote rather than a comparative win claim.

## v2.0 → v2.1 → v2.2 Ablation Story (Same Frozen `eval_hard.jsonl`)

| Version | Key Changes | Notif F1 | Spam FPR | Voice F1 | Amt EM | Merch F1 | Composite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **v2.0** | 39 rigid train families, CLS pooling, naive INT8 | 0.6063 | — | 0.4172 | — | — | — |
| **v2.1** | 125 compositional families, Mean-Pooling + Dropout(0.2) + `label_smoothing=0.05`, `dynamo=False` ONNX | **0.9184** | **0.0000** | 0.7468 (EN `0.5266`) | 0.9583 | 0.7734 | 3.3969 |
| **v2.2** | 166 train families, 50/50 task rebalance, entity-agnostic train merchants, `VOICE_LOSS_WEIGHT=1.4`, Selective FP32-head INT8 | 0.8898 | **0.0000** | **0.9169** (EN **`0.9629`**) | **0.9673** | **0.8170** | **3.5910** |

## Transparent Known Error Modes (v2.2)

- **Promo → Non-Financial Alert (`32/112` promos)**: With `0.00%` Spam FPR (`0` false alarms on genuine financial alerts), `32/112` promotional notifications are routed to non-financial `BILL_OR_ORDER_ALERT` rather than `SPAM_PROMO_OTP`.
- **Voice `SPLIT_RETURN -> INCOME` (`15/42`)**: Short, context-light reimbursement phrases (`"rahul sent 200 back"`) occasionally map to `INCOME` instead of `SPLIT_RETURN`.

See [CONTRIBUTING_TASKS.md](CONTRIBUTING_TASKS.md) for completed v2.2 tracks and open **v2.3** contributor tracks, and `hf_space/` for the Free CPU Gradio Space.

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

CLI & Cloud Boss Benchmark usage:
```powershell
python -m src.indic_fin_edge --mode voice --text "kal raat coffee pe 180 uda diye"

# Cloud LLM Boss Benchmark (reads GROQ_API_KEY / GEMINI_API_KEY / NVIDIA_API_KEY from env)
python -m src.benchmark_llms --provider all --limit 100
python -m src.compare_benchmarks
```

## Free Static WebAssembly Space Deployment (`hf_space_static/`)

Upload these 4 zero-build-step static files directly to [`anish595/indic-fin-edge-v2-demo`](https://huggingface.co/spaces/anish595/indic-fin-edge-v2-demo) (HuggingFace Static Space SDK — free forever, zero backend):
1. `hf_space_static/README.md` (`sdk: static` YAML frontmatter)
2. `hf_space_static/index.html`
3. `hf_space_static/style.css`
4. `hf_space_static/app.js` (`onnxruntime-web@1.20.1` single-threaded WASM + Browser Cache API + 1-to-1 JS WordPiece/BIO parity)

## LinkedIn Launch Carousel Pack (`assets/linkedin/`)

Clean 3-slide white-theme editorial launch pack (`src/generate_linkedin_pack.py`) comparing `IndicFin-Edge (32.3 MB Offline)` vs `35B Cloud LLM (NVIDIA NIM)` vs `Traditional Regex Rules`:
- **3-Page Swipeable Carousel PDF**: [`assets/linkedin/IndicFin_Edge_LinkedIn_Carousel.pdf`](assets/linkedin/IndicFin_Edge_LinkedIn_Carousel.pdf)
- **Slides**: [`slide1_speed_cost_privacy.png`](assets/linkedin/slide1_speed_cost_privacy.png), [`slide2_accuracy_head_to_head.png`](assets/linkedin/slide2_accuracy_head_to_head.png), [`slide3_english_hinglish_india.png`](assets/linkedin/slide3_english_hinglish_india.png)
- **Copy & Launch Helper**: [`assets/linkedin/linkedin_post.txt`](assets/linkedin/linkedin_post.txt), [`assets/linkedin/first_comment.txt`](assets/linkedin/first_comment.txt), and `scripts/open_linkedin_launch.ps1`


