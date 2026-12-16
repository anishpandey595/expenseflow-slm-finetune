"""Zero-dependency Cloud LLM Boss Benchmark runner (Gemini Flash / Groq Llama-3).

Uses ONLY Python standard library (``urllib.request``, ``json``, ``os``, ``time``)
so it runs cleanly on low-spec laptops and CI without installing cloud SDKs.
Reads ``GEMINI_API_KEY`` or ``GROQ_API_KEY`` strictly from environment variables.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

from src.baseline_rules import predict_sample
from src.evaluator import evaluate_predictions, load_jsonl_samples
from src.modeling_spec import compute_composite_score
from src.schema import EdgeTrainingSample, NOTIFICATION_LABELS, VOICE_LABELS

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_PATH = ROOT_DIR / "data" / "eval_hard.jsonl"
DEFAULT_OUT_PATH = ROOT_DIR / "eval" / "llm_boss_benchmark.json"

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "groq": "llama-3.1-8b-instant",
}

# Estimated blended cost per 1M calls (~180 input + 45 output tokens/call), USD & INR (1 USD = 85 INR)
ESTIMATED_COST_PER_1M_USD: dict[str, float] = {
    "gemini": 36.0,
    "groq": 12.6,
}
USD_TO_INR = 85.0

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def stratified_eval_subset(
    samples: list[EdgeTrainingSample],
    limit: int = 200,
) -> list[EdgeTrainingSample]:
    """Select a deterministic stratified subset across (task_type, language)."""
    if limit <= 0 or limit >= len(samples):
        return list(samples)

    buckets: dict[tuple[str, str], list[EdgeTrainingSample]] = {}
    for s in samples:
        buckets.setdefault((s.task_type, s.language), []).append(s)

    selected: list[EdgeTrainingSample] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < limit:
        progressed = False
        for k in keys:
            if idx < len(buckets[k]) and len(selected) < limit:
                selected.append(buckets[k][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return selected


def build_zero_shot_prompt(sample: EdgeTrainingSample) -> str:
    """Build a fair, structured-JSON zero-shot prompt for Notification or Voice."""
    if sample.task_type == "notification":
        labels_str = ", ".join(NOTIFICATION_LABELS)
        role = "Indian financial SMS / UPI / commerce notification"
    else:
        labels_str = ", ".join(VOICE_LABELS)
        role = "Indian English / Romanized Hinglish voice expense log"

    return (
        f"Classify this {role} and extract entities as strict JSON ONLY (no markdown).\n"
        f"Allowed labels: [{labels_str}].\n"
        f"For SPAM_PROMO_OTP, set amount, merchant, and account to null.\n"
        f'Output schema: {{"label": "...", "amount": number_or_null, "merchant": string_or_null, "account": string_or_null}}\n'
        f"Input: {sample.text}"
    )


def parse_llm_json_response(
    raw_text: str,
    task_type: str,
) -> tuple[dict[str, Any], bool]:
    """Parse LLM text into a normalized prediction dict; returns ``(pred, parse_ok)``."""
    allowed = set(NOTIFICATION_LABELS if task_type == "notification" else VOICE_LABELS)
    fallback_label = "BILL_OR_ORDER_ALERT" if task_type == "notification" else "EXPENSE"

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()

    match = _JSON_OBJ_RE.search(cleaned)
    candidate = match.group(0) if match else cleaned

    try:
        parsed = json.loads(candidate)
        if not isinstance(parsed, dict):
            raise ValueError("JSON root must be an object")
    except Exception:
        return {
            "label": fallback_label,
            "amount": None,
            "merchant": None,
            "account": None,
        }, False

    raw_label = str(parsed.get("label", "")).strip().upper()
    label = raw_label if raw_label in allowed else fallback_label

    if task_type == "notification" and label == "SPAM_PROMO_OTP":
        return {"label": label, "amount": None, "merchant": None, "account": None}, True

    raw_amt = parsed.get("amount")
    amount: Optional[float] = None
    if isinstance(raw_amt, (int, float)) and not isinstance(raw_amt, bool):
        amount = float(raw_amt)
    elif isinstance(raw_amt, str):
        num_str = re.sub(r"[^0-9.]", "", raw_amt.replace(",", ""))
        if num_str:
            try:
                amount = float(num_str)
            except ValueError:
                amount = None

    merchant = parsed.get("merchant")
    merchant = str(merchant).strip() if isinstance(merchant, str) and merchant.strip() else None
    account = parsed.get("account")
    account = str(account).strip() if isinstance(account, str) and account.strip() else None

    return {
        "label": label,
        "amount": amount,
        "merchant": merchant,
        "account": account,
    }, True


def _call_gemini(prompt: str, model: str, api_key: str, timeout: float = 20.0) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        f"?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 128},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["candidates"][0]["content"]["parts"][0]["text"])


def _call_groq(prompt: str, model: str, api_key: str, timeout: float = 20.0) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 128,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["choices"][0]["message"]["content"])


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)


def run_llm_benchmark(
    *,
    provider: str = "gemini",
    model: Optional[str] = None,
    eval_path: Path = DEFAULT_EVAL_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    limit: int = 200,
    dry_run: bool = False,
    caller_override: Optional[Callable[[str], str]] = None,
) -> dict[str, Any]:
    """Run zero-shot Cloud LLM benchmark on frozen ``eval_hard.jsonl``."""
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unsupported provider {provider!r}; expected one of {sorted(DEFAULT_MODELS)}")
    model_name = model or DEFAULT_MODELS[provider]

    api_key = ""
    if not dry_run and caller_override is None:
        env_var = "GEMINI_API_KEY" if provider == "gemini" else "GROQ_API_KEY"
        api_key = os.environ.get(env_var, "").strip()
        if not api_key:
            raise RuntimeError(
                f"Missing {env_var} environment variable. Set {env_var} or pass --dry-run."
            )

    all_samples = load_jsonl_samples(eval_path)
    samples = stratified_eval_subset(all_samples, limit=limit)

    preds: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    parse_failures = 0

    for s in samples:
        prompt = build_zero_shot_prompt(s)
        t0 = time.perf_counter()
        if caller_override is not None:
            raw_reply = caller_override(prompt)
        elif dry_run:
            # Deterministic offline dry-run simulation using baseline rules formatted as JSON
            sim = predict_sample(s)
            raw_reply = json.dumps({
                "label": sim["label"],
                "amount": sim["amount"],
                "merchant": sim["merchant"],
                "account": sim["account"],
            })
        elif provider == "gemini":
            raw_reply = _call_gemini(prompt, model_name, api_key)
        else:
            raw_reply = _call_groq(prompt, model_name, api_key)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        parsed_pred, ok = parse_llm_json_response(raw_reply, s.task_type)
        if not ok:
            parse_failures += 1
        preds.append(parsed_pred)

    metrics = evaluate_predictions(samples, preds)
    sorted_lat = sorted(latencies_ms)
    cost_usd = ESTIMATED_COST_PER_1M_USD[provider]
    entry = {
        "provider": provider,
        "model": model_name,
        "display_name": f"{provider.capitalize()} ({model_name})",
        "eval_count": len(samples),
        "is_dry_run": dry_run,
        "p50_ms": _percentile(sorted_lat, 50.0),
        "p95_ms": _percentile(sorted_lat, 95.0),
        "json_parse_failure_rate": round(parse_failures / max(1, len(samples)), 4),
        "est_cost_1m_usd": cost_usd,
        "est_cost_1m_inr": round(cost_usd * USD_TO_INR, 2),
        "composite_score": compute_composite_score(metrics),
        "metrics": metrics,
    }

    existing_models: list[dict[str, Any]] = []
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            existing_models = [
                m for m in old.get("models", [])
                if not (m.get("provider") == provider and m.get("model") == model_name)
            ]
        except Exception:
            existing_models = []
    existing_models.append(entry)

    payload = {
        "eval_path": str(eval_path.name),
        "models": existing_models,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Cloud LLMs (Gemini/Groq) on frozen eval_hard.jsonl."
    )
    parser.add_argument("--provider", choices=["gemini", "groq"], default="gemini")
    parser.add_argument("--model", default=None, help="Override provider default model.")
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true", help="Run offline simulation without API keys.")
    args = parser.parse_args()

    result = run_llm_benchmark(
        provider=args.provider,
        model=args.model,
        eval_path=args.eval_path,
        out_path=args.out,
        limit=args.limit,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
