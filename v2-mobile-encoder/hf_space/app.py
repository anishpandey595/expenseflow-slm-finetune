"""Free CPU HuggingFace Space Gradio Demo for IndicFin-Edge v2.2 (32.27 MB INT8 ONNX).

Zero PyTorch / transformers dependency — runs purely on onnxruntime + Rust tokenizers.
"""

from __future__ import annotations

import html
import math
import re
import time
from pathlib import Path
from typing import Any, Optional

import gradio as gr
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

HF_REPO_ID = "anish595/indic-fin-edge-v2-onnx"
MAX_LENGTH = 128

NOTIF_LABELS = ["EXPENSE", "INCOME", "BILL_OR_ORDER_ALERT", "SPAM_PROMO_OTP"]
VOICE_LABELS = ["EXPENSE", "INCOME", "LENT", "BORROWED", "SPLIT_RETURN", "SAVINGS"]
BIO_TAGS = ["O", "B-AMT", "I-AMT", "B-MERCH", "I-MERCH", "B-ACC", "I-ACC"]

_TOKEN_RE = re.compile(
    r"[A-Za-z0-9._-]+@[A-Za-z0-9.-]+"
    r"|\d+(?:,\d+)*(?:\.\d+)?"
    r"|[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*"
    r"|\S"
)
_AMT_RE = re.compile(r"(?:rs\.?|inr|₹)?\s*(\d+(?:,\d+)*(?:\.\d+)?)", re.IGNORECASE)

PRESETS: list[list[str]] = [
    [
        "Notification",
        "Dear UPI user A/C X3266 debited by 51.00 on date 14Dec26 trf to Pankaj Sehgal Refno 634812345678",
    ],
    [
        "Notification",
        "Avl Bal Rs 14,520.00 after Rs 89.00 spent at Zepto Marketplace on Jupiter X3266",
    ],
    [
        "Notification",
        "Rs 500 credited to your Myntra promo wallet - shop before midnight",
    ],
    [
        "Notification",
        "Jio recharge 299",
    ],
    [
        "Voice",
        "Jio recharge 299",
    ],
    [
        "Voice",
        "kal raat coffee pe 180 uda diye",
    ],
    [
        "Voice",
        "nishtha ne 50 return kiye instamart ke",
    ],
    [
        "Voice",
        "Rohan bhai se freelance ke 4,500 aaye aaj",
    ],
]

_SESSION: Optional[ort.InferenceSession] = None
_TOKENIZER: Optional[Tokenizer] = None


def _load_runtime() -> tuple[ort.InferenceSession, Tokenizer]:
    global _SESSION, _TOKENIZER
    if _SESSION is None or _TOKENIZER is None:
        onnx_path = Path(hf_hub_download(repo_id=HF_REPO_ID, filename="model_int8.onnx"))
        tok_path = Path(hf_hub_download(repo_id=HF_REPO_ID, filename="tokenizer.json"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        _SESSION = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        tok = Tokenizer.from_file(str(tok_path))
        tok.enable_truncation(max_length=MAX_LENGTH)
        tok.enable_padding(length=MAX_LENGTH)
        _TOKENIZER = tok
    return _SESSION, _TOKENIZER


def _softmax(vals: list[float]) -> list[float]:
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    s = sum(exps)
    return [e / s for e in exps]


def _decode_entities(tokens: list[str], word_ids: list[Optional[int]], bio_logits: np.ndarray) -> dict[str, Any]:
    pred_ids = np.argmax(bio_logits, axis=-1).tolist()
    tags = ["O"] * len(tokens)
    seen: set[int] = set()
    for wid, pid in zip(word_ids, pred_ids):
        if wid is None or wid in seen:
            continue
        if 0 <= wid < len(tokens):
            tags[wid] = BIO_TAGS[int(pid)]
            seen.add(wid)

    # Orphan I-X -> B-X repair
    prev_ent: Optional[str] = None
    for i, tag in enumerate(tags):
        if tag == "O":
            prev_ent = None
        else:
            prefix, ent = tag.split("-", 1)
            if prefix == "I" and prev_ent != ent:
                tags[i] = f"B-{ent}"
            prev_ent = ent

    spans: dict[str, list[str]] = {"AMT": [], "MERCH": [], "ACC": []}
    cur_t: Optional[str] = None
    cur_w: list[str] = []
    for tok, tag in zip(tokens, tags):
        if tag == "O":
            if cur_t and cur_w and not spans[cur_t]:
                spans[cur_t] = cur_w
            cur_t, cur_w = None, []
            continue
        p, e = tag.split("-", 1)
        if p == "B":
            if cur_t and cur_w and not spans[cur_t]:
                spans[cur_t] = cur_w
            cur_t, cur_w = e, [tok]
        else:
            cur_w.append(tok)
    if cur_t and cur_w and not spans[cur_t]:
        spans[cur_t] = cur_w

    amt_raw = " ".join(spans["AMT"]) if spans["AMT"] else None
    amt_val = None
    if amt_raw:
        m = _AMT_RE.search(amt_raw)
        if m:
            amt_val = float(m.group(1).replace(",", ""))
    return {
        "amount": amt_val,
        "merchant": " ".join(spans["MERCH"]) if spans["MERCH"] else None,
        "account": " ".join(spans["ACC"]) if spans["ACC"] else None,
        "bio_tags": tags,
    }


def _render_entity_chips(
    label: str,
    confidence: float,
    latency_ms: float,
    amount: Optional[float],
    merchant: Optional[str],
    account: Optional[str],
) -> str:
    needs_conf = 0.45 <= confidence <= 0.80
    conf_badge = (
        "<span style='background:#f59e0b;color:#111;padding:3px 8px;border-radius:6px;font-weight:600;'>Needs Confirmation</span>"
        if needs_conf
        else "<span style='background:#10b981;color:#fff;padding:3px 8px;border-radius:6px;font-weight:600;'>High Confidence</span>"
    )
    amt_str = f"₹{amount:,.2f}" if amount is not None else "—"
    merch_str = html.escape(merchant) if merchant else "—"
    acc_str = html.escape(account) if account else "—"
    return f"""
    <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;padding:12px;background:#0f172a;border-radius:10px;color:#f8fafc;">
      <span style="background:#38bdf8;color:#0f172a;padding:4px 10px;border-radius:6px;font-weight:700;">{html.escape(label)}</span>
      {conf_badge}
      <span style="background:#1e293b;padding:4px 10px;border-radius:6px;">⏱ {latency_ms:.2f} ms (CPU)</span>
      <span style="background:#14532d;color:#bbf7d0;padding:4px 10px;border-radius:6px;"><b>AMOUNT:</b> {amt_str}</span>
      <span style="background:#312e81;color:#c7d2fe;padding:4px 10px;border-radius:6px;"><b>MERCHANT:</b> {merch_str}</span>
      <span style="background:#3f3f46;color:#e4e4e7;padding:4px 10px;border-radius:6px;"><b>ACCOUNT:</b> {acc_str}</span>
    </div>
    """


def parse_input(mode: str, text: str) -> tuple[str, dict[str, float], dict[str, Any]]:
    if not text or not text.strip():
        return "<p>Enter a notification or voice clause above.</p>", {}, {}

    session, tokenizer = _load_runtime()
    tokens = _TOKEN_RE.findall(text) or ["[PAD]"]
    enc = tokenizer.encode(tokens, is_pretokenized=True)
    input_ids = np.asarray([enc.ids[:MAX_LENGTH]], dtype=np.int64)
    attention_mask = np.asarray([enc.attention_mask[:MAX_LENGTH]], dtype=np.int64)

    t0 = time.perf_counter()
    notif_logits, voice_logits, bio_logits = session.run(
        None, {"input_ids": input_ids, "attention_mask": attention_mask}
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    if mode == "Notification":
        labels = NOTIF_LABELS
        probs = _softmax(notif_logits[0].tolist())
    else:
        labels = VOICE_LABELS
        probs = _softmax(voice_logits[0].tolist())

    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    label = labels[best_idx]
    confidence = float(probs[best_idx])
    prob_dict = {lbl: round(float(p), 4) for lbl, p in zip(labels, probs)}

    entities = _decode_entities(tokens, enc.word_ids[:MAX_LENGTH], bio_logits[0])
    if mode == "Notification" and label == "SPAM_PROMO_OTP":
        entities = {"amount": None, "merchant": None, "account": None, "bio_tags": ["O"] * len(tokens)}

    chips_html = _render_entity_chips(
        label=label,
        confidence=confidence,
        latency_ms=latency_ms,
        amount=entities["amount"],
        merchant=entities["merchant"],
        account=entities["account"],
    )
    json_out = {
        "mode": mode.lower(),
        "label": label,
        "confidence": round(confidence, 4),
        "latency_ms": round(latency_ms, 2),
        "amount": entities["amount"],
        "merchant": entities["merchant"],
        "account": entities["account"],
        "tokens": tokens,
        "bio_tags": entities["bio_tags"],
    }
    return chips_html, prob_dict, json_out


with gr.Blocks(title="IndicFin-Edge v2.2 — Sub-35 MB Financial Parser") as demo:
    gr.Markdown(
        "# 💸 IndicFin-Edge v2.2 (`32.27 MB` Selective-INT8 ONNX)\n"
        "Zero-PyTorch Dual-Head + BIO NER parser for **Indian English & Romanized Hinglish** "
        "bank SMS, UPI pushes, spam traps, and voice logs (`3.5910` OOD Composite, `0.9169` Voice F1, "
        "`0.8898` Notif F1, `0.9673` Amount EM, `0.00%` Spam FPR, `50.97 ms` CPU P50). "
        "Model: [`anish595/indic-fin-edge-v2-onnx`](https://huggingface.co/anish595/indic-fin-edge-v2-onnx)."
    )
    with gr.Row():
        mode_radio = gr.Radio(["Notification", "Voice"], value="Notification", label="Dual-Head Mode")
        text_box = gr.Textbox(
            lines=2,
            label="Notification SMS / Voice Log",
            placeholder="Paste an Indian bank SMS, Zepto/UPI push, or Hinglish voice log...",
        )
    run_btn = gr.Button("Parse on CPU (INT8 ONNX)", variant="primary")
    chips_out = gr.HTML(label="Extracted Result")
    with gr.Row():
        probs_out = gr.Label(num_top_classes=6, label="Head Confidence Breakdown")
        json_out = gr.JSON(label="Structured JSON + BIO Tags")

    gr.Examples(
        examples=PRESETS,
        inputs=[mode_radio, text_box],
        outputs=[chips_out, probs_out, json_out],
        fn=parse_input,
        cache_examples=False,
    )
    run_btn.click(fn=parse_input, inputs=[mode_radio, text_box], outputs=[chips_out, probs_out, json_out])


if __name__ == "__main__":
    demo.launch()
