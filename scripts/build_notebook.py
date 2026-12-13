"""Generate clean nbformat v4 Kaggle T4 Unsloth QLoRA notebook."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _md_cell(source: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def _code_cell(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def build_notebook() -> dict[str, Any]:
    cells = [
        _md_cell(
            """
# ExpenseFlow AI — Qwen2.5-3B-Instruct Unsloth QLoRA 4-bit Fine-Tuning (Kaggle T4)

Fine-tunes `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` on **1,200 PII-free Indian Bank/UPI SMS + Hinglish voice logs** (`data/train.jsonl`), evaluates on **200 held-out hard edge cases** (`data/eval.jsonl`), saves `eval/finetuned_qwen25_3b_preds.jsonl`, and exports both the **LoRA adapter** and **`q4_k_m` GGUF** to HuggingFace (`anish595/expenseflow-qwen2.5-3b-upi-hinglish`).

**Kaggle Settings Required:**
- Accelerator: **GPU T4 x2** (or **GPU T4**, 15 GB VRAM)
- Internet: **ON**
- Kaggle Secrets: Add `HF_TOKEN` (HuggingFace Write token)
"""
        ),
        _code_cell(
            """
%%capture
!pip install --no-deps bitsandbytes accelerate xformers==0.0.29.post3 peft trl triton cut_cross_entropy unsloth_zoo
!pip install sentencepiece protobuf "datasets>=3.0.0" huggingface_hub hf_transfer unsloth
"""
        ),
        _code_cell(
            """
import os
import json
import time
from pathlib import Path

# 1. Load HF_TOKEN from Kaggle Secrets (or environment fallback)
HF_TOKEN = os.getenv("HF_TOKEN", "")
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    print("Loaded HF_TOKEN from Kaggle Secrets.")
except Exception:
    if HF_TOKEN:
        print("Loaded HF_TOKEN from environment.")
    else:
        print("WARNING: HF_TOKEN not found. Hub push step will be skipped unless set.")

HF_REPO_ID = "anish595/expenseflow-qwen2.5-3b-upi-hinglish"
GITHUB_REPO_URL = "https://github.com/anishpandey595/expenseflow-slm-finetune.git"

# 2. Ensure repo & datasets are available locally in Kaggle working dir
if not Path("data/train.jsonl").exists():
    os.system(f"git clone {GITHUB_REPO_URL} repo_tmp")
    os.system("cp -r repo_tmp/data repo_tmp/src repo_tmp/eval .")

TRAIN_PATH = Path("data/train.jsonl")
EVAL_PATH = Path("data/eval.jsonl")
PREDS_OUT_PATH = Path("eval/finetuned_qwen25_3b_preds.jsonl")
assert TRAIN_PATH.exists() and EVAL_PATH.exists(), "Dataset files missing!"
print(f"Train file: {TRAIN_PATH}, Eval file: {EVAL_PATH}")
"""
        ),
        _code_cell(
            """
import torch
from unsloth import FastLanguageModel

MAX_SEQ_LENGTH = 1024
DTYPE = None  # Auto-detect (float16 on T4)
LOAD_IN_4BIT = True

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=DTYPE,
    load_in_4bit=LOAD_IN_4BIT,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
    use_rslora=False,
    loftq_config=None,
)
model.print_trainable_parameters()
"""
        ),
        _code_cell(
            """
from datasets import load_dataset

train_ds = load_dataset("json", data_files=str(TRAIN_PATH), split="train")

def format_chat_prompts(examples):
    texts = [
        tokenizer.apply_chat_template(
            convo, tokenize=False, add_generation_prompt=False
        )
        for convo in examples["messages"]
    ]
    return {"text": texts}

train_ds = train_ds.map(format_chat_prompts, batched=True)
print(f"Prepared {len(train_ds)} formatted training samples.")
print(train_ds[0]["text"][:400])
"""
        ),
        _code_cell(
            """
from trl import SFTTrainer, SFTConfig
from unsloth import is_bfloat16_supported

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_num_proc=2,
    packing=False,
    args=SFTConfig(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=15,
        num_train_epochs=2,
        learning_rate=2e-4,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=20,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        output_dir="outputs",
        report_to="none",
    ),
)

trainer_stats = trainer.train()
print("Training complete:", trainer_stats.metrics)
"""
        ),
        _code_cell(
            """
# Evaluate on all 200 held-out samples and save predictions JSONL
FastLanguageModel.for_inference(model)

eval_rows = [json.loads(line) for line in EVAL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
PREDS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

preds = []
for idx, row in enumerate(eval_rows):
    prompt_messages = row["messages"][:2]  # system + user
    inputs = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda")

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs,
            max_new_tokens=192,
            use_cache=True,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    gen_tokens = outputs[0][inputs.shape[1]:]
    raw_output = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    preds.append({
        "id": row["id"],
        "raw_output": raw_output,
        "latency_ms": latency_ms,
    })
    if (idx + 1) % 25 == 0:
        print(f"Evaluated {idx + 1}/{len(eval_rows)} samples...")

with PREDS_OUT_PATH.open("w", encoding="utf-8", newline="\\n") as fh:
    for item in preds:
        fh.write(json.dumps(item, ensure_ascii=False) + "\\n")

print(f"Saved {len(preds)} predictions to {PREDS_OUT_PATH}")
"""
        ),
        _code_cell(
            """
# Push LoRA adapter + q4_k_m GGUF to HuggingFace Hub
if HF_TOKEN:
    model.push_to_hub(HF_REPO_ID, token=HF_TOKEN)
    tokenizer.push_to_hub(HF_REPO_ID, token=HF_TOKEN)
    model.push_to_hub_gguf(
        HF_REPO_ID,
        tokenizer,
        quantization_method="q4_k_m",
        token=HF_TOKEN,
    )
    print(f"Successfully pushed LoRA + q4_k_m GGUF to https://huggingface.co/{HF_REPO_ID}")
else:
    model.save_pretrained("outputs/lora_adapter")
    tokenizer.save_pretrained("outputs/lora_adapter")
    print("HF_TOKEN missing; saved LoRA adapter locally to outputs/lora_adapter")
"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    out_path = Path("notebooks/train_qwen25_3b_unsloth_t4.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(nb, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"Wrote valid nbformat v4 notebook -> {out_path}")


if __name__ == "__main__":
    main()
