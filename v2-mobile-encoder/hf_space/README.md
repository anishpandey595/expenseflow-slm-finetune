---
title: IndicFin-Edge v2.2 — Sub-35 MB Financial Parser
emoji: 💸
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# IndicFin-Edge v2.2 (32.27 MB Selective-INT8 ONNX)

Zero-PyTorch CPU demo for [`anish595/indic-fin-edge-v2-onnx`](https://huggingface.co/anish595/indic-fin-edge-v2-onnx) — a Dual-Head + BIO NER `MiniLM-L12` encoder quantized to Selective INT8 (`QUInt8` backbone + FP32 linear heads) for Indian English & Romanized Hinglish bank SMS, UPI pushes, spam traps, and voice logs (`3.5910` OOD Composite, `0.9169` Voice F1, `0.8898` Notif F1, `0.9673` Amount EM, `0.00%` Spam FPR, `50.97 ms` CPU P50).
