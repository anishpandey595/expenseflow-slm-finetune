"""Benchmark harness CLI for Regex Baseline, Fine-Tuned Qwen2.5-3B, Gemini Flash, and Groq Llama."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from src.evaluator import evaluate_predictions, load_jsonl, render_benchmark_chart
from src.schema import SYSTEM_PROMPT, ExpenseExtraction

_TRAP_KEYWORDS_RE = re.compile(
    r"(?:\botp\b|one time password|do not share|pre-approved|apply today|flat \d+% off|"
    r"order now|energy dips|munch on|\bfailed\b|insufficient balance|pin was changed|"
    r"download statement)",
    flags=re.IGNORECASE,
)
_BALANCE_ONLY_RE = re.compile(r"^\s*avl\s+bal\b", flags=re.IGNORECASE)
_AMOUNT_RE = re.compile(
    r"(?:rs\.?|inr|₹)\s*([0-9][0-9,]*(?:\.\d{1,2})?)|"
    r"debited\s+by\s+([0-9][0-9,]*(?:\.\d{1,2})?)",
    flags=re.IGNORECASE,
)
_ACCOUNT_RE = re.compile(r"\b(XX\d{4})\b", flags=re.IGNORECASE)
_MERCHANT_AT_RE = re.compile(
    r"(?:to VPA\s+\S+\s*\(([^)]+)\)|trf to\s+([A-Za-z0-9 .&'-]+?)(?:\s+Refno|\s*$)|"
    r"\bat\s+([A-Za-z0-9 .&'-]+?)(?:\s+on\s+|\s*$)|"
    r"\bto\s+([A-Za-z0-9 .&'-]+?)\s*\()",
    flags=re.IGNORECASE,
)


def parse_with_regex_baseline(text: str) -> ExpenseExtraction:
    """Deterministic regex baseline parser (represents pre-SLM rule engine)."""
    if _TRAP_KEYWORDS_RE.search(text) or _BALANCE_ONLY_RE.search(text):
        return ExpenseExtraction(
            is_transaction=False,
            type="ignore",
            amount=None,
            currency="INR",
            merchant=None,
            category=None,
            payment_mode=None,
            account_hint=None,
            confidence=0.85,
        )

    # Strip trailing balance clause so Avl Bal does not override transaction amount
    cleaned = re.split(r"(?:Avl\s+Bal|Avl\s+Limit|Bal:)", text, maxsplit=1, flags=re.IGNORECASE)[0]
    amt_match = _AMOUNT_RE.search(cleaned)
    if not amt_match:
        return ExpenseExtraction(
            is_transaction=False,
            type="ignore",
            amount=None,
            currency="INR",
            merchant=None,
            category=None,
            payment_mode=None,
            account_hint=None,
            confidence=0.60,
        )

    raw_amt = (amt_match.group(1) or amt_match.group(2) or "").replace(",", "")
    amount = round(float(raw_amt), 2)

    lower = cleaned.lower()
    if "refund" in lower:
        txn_type = "refund"
        category = "Refund"
    elif "credited" in lower or "received" in lower or "salary" in lower:
        txn_type = "credit"
        category = "Salary" if "salary" in lower else "Transfer"
    else:
        txn_type = "debit"
        category = "Other"

    acct_match = _ACCOUNT_RE.search(cleaned)
    acct = acct_match.group(1).upper() if acct_match else None

    merchant = None
    m_match = _MERCHANT_AT_RE.search(cleaned)
    if m_match:
        for grp in m_match.groups():
            if grp and grp.strip() and "..." not in grp:
                merchant = grp.strip()
                break

    if "card" in lower:
        mode = "Card"
    elif "netbanking" in lower:
        mode = "NetBanking"
    elif "wallet" in lower:
        mode = "Wallet"
    elif "upi" in lower or "gpay" in lower or "phonepe" in lower or "paytm" in lower or "trf to" in lower:
        mode = "UPI"
    else:
        mode = "Unknown"

    return ExpenseExtraction(
        is_transaction=True,
        type=txn_type,
        amount=amount,
        currency="INR",
        merchant=merchant,
        category=category,
        payment_mode=mode,
        account_hint=acct,
        confidence=0.75,
    )


def run_regex_baseline(eval_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run regex baseline over eval records and capture per-item latency."""
    preds: list[dict[str, Any]] = []
    for row in eval_records:
        t0 = time.perf_counter()
        parsed = parse_with_regex_baseline(row["raw_input"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        preds.append(
            {
                "id": row["id"],
                "parsed": parsed.to_canonical_dict(),
                "raw_output": parsed.to_canonical_json(),
                "latency_ms": round(elapsed_ms, 4),
            }
        )
    return preds


def _call_gemini_flash(raw_input: str, api_key: str, model: str = "gemini-2.0-flash") -> tuple[str, float]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": raw_input}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    t0 = time.perf_counter()
    with httpx.Client(timeout=20.0) as client:
        resp = client.post(url, params={"key": api_key}, json=payload)
        resp.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return text, round(elapsed_ms, 2)


def _call_groq_llama(raw_input: str, api_key: str, model: str = "llama-3.1-8b-instant") -> tuple[str, float]:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": raw_input},
        ],
    }
    t0 = time.perf_counter()
    with httpx.Client(timeout=20.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    data = resp.json()
    text = data["choices"][0]["message"]["content"]
    return text, round(elapsed_ms, 2)


def run_api_model(
    eval_records: list[dict[str, Any]],
    provider: str,
    api_key: str,
) -> list[dict[str, Any]]:
    """Run BYOK cloud LLM evaluation for Gemini Flash or Groq Llama."""
    preds: list[dict[str, Any]] = []
    for row in eval_records:
        try:
            if provider == "gemini":
                raw_out, latency_ms = _call_gemini_flash(row["raw_input"], api_key)
            elif provider == "groq":
                raw_out, latency_ms = _call_groq_llama(row["raw_input"], api_key)
            else:
                raise ValueError(f"Unknown provider: {provider}")
        except Exception as exc:  # noqa: BLE001
            raw_out = f"ERROR: {type(exc).__name__}"
            latency_ms = 0.0
        preds.append({"id": row["id"], "raw_output": raw_out, "latency_ms": latency_ms})
    return preds


def run_benchmark(
    eval_path: Path,
    results_out: Path,
    chart_out: Path,
    baseline_only: bool = True,
    finetuned_preds_path: Path | None = None,
    with_gemini: bool = False,
    with_groq: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Execute selected benchmark evaluations and write JSON + PNG chart."""
    eval_records = load_jsonl(eval_path)
    if limit is not None and limit > 0:
        eval_records = eval_records[:limit]

    results: list[dict[str, Any]] = []

    baseline_preds = run_regex_baseline(eval_records)
    results.append(
        evaluate_predictions(
            eval_records,
            baseline_preds,
            model_name="Regex Baseline",
            model_key="regex_baseline",
        )
    )

    if not baseline_only and finetuned_preds_path and finetuned_preds_path.exists():
        ft_preds = load_jsonl(finetuned_preds_path)
        results.append(
            evaluate_predictions(
                eval_records,
                ft_preds,
                model_name="Qwen2.5-3B QLoRA (GGUF)",
                model_key="finetuned_qwen25_3b_gguf",
            )
        )

    if not baseline_only and with_gemini:
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not gemini_key:
            raise RuntimeError("GEMINI_API_KEY is not set in environment.")
        gemini_preds = run_api_model(eval_records, "gemini", gemini_key)
        results.append(
            evaluate_predictions(
                eval_records,
                gemini_preds,
                model_name="Gemini Flash (BYOK)",
                model_key="gemini_flash",
            )
        )

    if not baseline_only and with_groq:
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if not groq_key:
            raise RuntimeError("GROQ_API_KEY is not set in environment.")
        groq_preds = run_api_model(eval_records, "groq", groq_key)
        results.append(
            evaluate_predictions(
                eval_records,
                groq_preds,
                model_name="Groq Llama 8B (BYOK)",
                model_key="groq_llama",
            )
        )

    results_out.parent.mkdir(parents=True, exist_ok=True)
    with results_out.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump({"eval_file": str(eval_path), "results": results}, fh, indent=2)

    render_benchmark_chart(results, chart_out)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ExpenseFlow SLM benchmark harness.")
    parser.add_argument("--eval-path", type=Path, default=Path("data/eval.jsonl"))
    parser.add_argument("--baseline-only", action="store_true", help="Run only deterministic regex baseline")
    parser.add_argument("--finetuned-preds", type=Path, default=Path("eval/finetuned_qwen25_3b_preds.jsonl"))
    parser.add_argument("--with-gemini", action="store_true")
    parser.add_argument("--with-groq", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--results-out", type=Path, default=None)
    parser.add_argument("--chart-out", type=Path, default=Path("assets/benchmark_comparison.png"))
    args = parser.parse_args()

    out_path = args.results_out or (
        Path("eval/baseline_results.json") if args.baseline_only else Path("eval/benchmark_results.json")
    )
    results = run_benchmark(
        eval_path=args.eval_path,
        results_out=out_path,
        chart_out=args.chart_out,
        baseline_only=args.baseline_only,
        finetuned_preds_path=args.finetuned_preds,
        with_gemini=args.with_gemini,
        with_groq=args.with_groq,
        limit=args.limit,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
