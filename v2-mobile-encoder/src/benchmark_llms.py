"""Zero-dependency Cloud LLM Boss Benchmark runner (Groq / Gemini / NVIDIA NIM).

Uses ONLY Python standard library (``urllib.request``, ``json``, ``os``, ``time``)
so it runs cleanly on low-spec laptops and CI without installing cloud SDKs.
Reads ``GROQ_API_KEY``, ``GEMINI_API_KEY``, and ``NVIDIA_API_KEY`` strictly from
environment variables and never prints or persists secret values.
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

PROVIDER_ENV_VARS: dict[str, str] = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
}

PROVIDER_DISPLAY_NAMES: dict[str, str] = {
    "groq": "Groq",
    "gemini": "Gemini",
    "nvidia": "NVIDIA NIM",
}

DEFAULT_MODELS: dict[str, str] = {
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-2.5-flash",
    "nvidia": "qwen/qwen4-35b-a3b",
}

FALLBACK_MODELS: dict[str, str] = {
    "groq": "llama-3.1-8b-instant",
    "gemini": "gemini-2.0-flash",
    "nvidia": "minimaxai/minimax-m3.1-flash",
}

NVIDIA_CANDIDATE_MODELS: list[str] = [
    "qwen/qwen4-35b-a3b",
    "minimaxai/minimax-m3.1-flash",
    "z-ai/glm-5.3-flash",
]

DEFAULT_MAX_TOKENS = 512

# Estimated blended cost per 1M calls (~180 input + 45 output tokens/call), USD & INR (1 USD = 85 INR)
ESTIMATED_COST_PER_1M_USD: dict[str, float] = {
    "groq": 35.0,
    "gemini": 36.0,
    "nvidia": 45.0,
}
USD_TO_INR = 85.0

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_SECRET_SCRUB_RE = re.compile(
    r"(gsk_[A-Za-z0-9_\-]{8,}|AIza[A-Za-z0-9_\-]{10,}|nvapi-[A-Za-z0-9_\-]{8,}|Bearer\s+[A-Za-z0-9_\-\.]+)",
    re.IGNORECASE,
)


def scrub_secrets(text: str, extra_secrets: Optional[list[str]] = None) -> str:
    """Remove API keys or token patterns from any error/log string."""
    cleaned = _SECRET_SCRUB_RE.sub("[REDACTED]", text)
    if extra_secrets:
        for secret in extra_secrets:
            if secret and len(secret) >= 6:
                cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def stratified_eval_subset(
    samples: list[EdgeTrainingSample],
    limit: int = 200,
) -> list[EdgeTrainingSample]:
    """Select a deterministic stratified subset across (task_type, language) and label classes."""
    if limit <= 0 or limit >= len(samples):
        return list(samples)

    # Group by (task_type, language) -> label -> samples
    nested: dict[tuple[str, str], dict[str, list[EdgeTrainingSample]]] = {}
    for s in samples:
        tl = (s.task_type, s.language)
        nested.setdefault(tl, {}).setdefault(s.label, []).append(s)

    # Flatten each (task_type, language) bucket via round-robin across its label classes
    buckets: dict[tuple[str, str], list[EdgeTrainingSample]] = {}
    for tl, label_map in nested.items():
        ordered: list[EdgeTrainingSample] = []
        label_keys = sorted(label_map.keys())
        idx = 0
        while True:
            progressed = False
            for lk in label_keys:
                if idx < len(label_map[lk]):
                    ordered.append(label_map[lk][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        buckets[tl] = ordered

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
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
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


def build_gemini_request(
    prompt: str,
    model: str,
    api_key: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> urllib.request.Request:
    """Build Gemini ``generateContent`` request with API key strictly in ``x-goog-api-key`` header."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": max_tokens,
            "responseMimeType": "application/json",
        },
    }
    return urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )


def build_openai_compat_request(
    url: str,
    prompt: str,
    model: str,
    api_key: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    use_json_mode: bool = True,
) -> urllib.request.Request:
    """Build OpenAI-compatible chat completions request (Groq / NVIDIA NIM)."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if use_json_mode:
        payload["response_format"] = {"type": "json_object"}
    return urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "expenseflow-v2-benchmark/1.0",
        },
        method="POST",
    )


def _call_gemini(prompt: str, model: str, api_key: str, timeout: float = 25.0) -> str:
    req = build_gemini_request(prompt, model, api_key, max_tokens=DEFAULT_MAX_TOKENS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["candidates"][0]["content"]["parts"][0]["text"])


def _call_openai_compat(
    url: str,
    prompt: str,
    model: str,
    api_key: str,
    timeout: float = 30.0,
) -> str:
    req = build_openai_compat_request(
        url, prompt, model, api_key, max_tokens=DEFAULT_MAX_TOKENS, use_json_mode=True
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 400:
            req_plain = build_openai_compat_request(
                url, prompt, model, api_key, max_tokens=DEFAULT_MAX_TOKENS, use_json_mode=False
            )
            with urllib.request.urlopen(req_plain, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        else:
            raise
    return str(body["choices"][0]["message"].get("content") or "")


def _call_groq(prompt: str, model: str, api_key: str, timeout: float = 25.0) -> str:
    return _call_openai_compat(
        "https://api.groq.com/openai/v1/chat/completions", prompt, model, api_key, timeout=timeout
    )


def _call_nvidia(prompt: str, model: str, api_key: str, timeout: float = 30.0) -> str:
    return _call_openai_compat(
        "https://integrate.api.nvidia.com/v1/chat/completions", prompt, model, api_key, timeout=timeout
    )


def _select_healthy_nvidia_model(
    samples: list[EdgeTrainingSample],
    api_key: str,
    candidates: Optional[list[str]] = None,
) -> str:
    """Run a 3-sample preflight probe to pick the fastest healthy NVIDIA NIM model."""
    probe_samples = samples[: min(3, len(samples))]
    for candidate in (candidates or NVIDIA_CANDIDATE_MODELS):
        try:
            ok_count = 0
            for s in probe_samples:
                raw = _call_nvidia(build_zero_shot_prompt(s), candidate, api_key, timeout=20.0)
                _, ok = parse_llm_json_response(raw, s.task_type)
                if ok:
                    ok_count += 1
            if ok_count == len(probe_samples):
                return candidate
        except Exception:
            continue
    return DEFAULT_MODELS["nvidia"]


def _call_provider_with_retry(
    provider: str,
    prompt: str,
    model: str,
    api_key: str,
    max_retries: int = 4,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    """Call provider with exponential backoff on HTTP 429 / 5xx / transient network errors."""
    call_fn = {
        "gemini": _call_gemini,
        "groq": _call_groq,
        "nvidia": _call_nvidia,
    }[provider]

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return call_fn(prompt, model, api_key)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    wait_s = float(retry_after) if retry_after else (1.5 * (2 ** attempt))
                except ValueError:
                    wait_s = 1.5 * (2 ** attempt)
                sleep_fn(min(wait_s, 20.0))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt < max_retries:
                sleep_fn(min(1.5 * (2 ** attempt), 15.0))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)


def _save_benchmark_entries(
    out_path: Path,
    eval_path: Path,
    new_entries: list[dict[str, Any]],
) -> None:
    existing_models: list[dict[str, Any]] = []
    replace_keys = {(e.get("provider"), e.get("model")) for e in new_entries}
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            existing_models = [
                m for m in old.get("models", [])
                if (m.get("provider"), m.get("model")) not in replace_keys
            ]
        except Exception:
            existing_models = []
    existing_models.extend(new_entries)
    payload = {
        "eval_path": str(eval_path.name),
        "models": existing_models,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_llm_benchmark(
    *,
    provider: str = "gemini",
    model: Optional[str] = None,
    eval_path: Path = DEFAULT_EVAL_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    limit: int = 100,
    dry_run: bool = False,
    caller_override: Optional[Callable[[str], str]] = None,
    request_delay_s: float = 0.25,
) -> dict[str, Any]:
    """Run zero-shot Cloud LLM benchmark on frozen ``eval_hard.jsonl``."""
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unsupported provider {provider!r}; expected one of {sorted(DEFAULT_MODELS)}")
    model_name = model or DEFAULT_MODELS[provider]
    fallback_model = FALLBACK_MODELS.get(provider)

    api_key = ""
    if not dry_run and caller_override is None:
        env_var = PROVIDER_ENV_VARS[provider]
        api_key = os.environ.get(env_var, "").strip()
        if not api_key:
            raise RuntimeError(
                f"Missing {env_var} environment variable. Set {env_var} or pass --dry-run."
            )

    all_samples = load_jsonl_samples(eval_path)
    samples = stratified_eval_subset(all_samples, limit=limit)

    if provider == "nvidia" and model is None and not dry_run and caller_override is None:
        model_name = _select_healthy_nvidia_model(samples, api_key)

    preds: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    parse_failures = 0
    active_model = model_name

    for idx, s in enumerate(samples):
        prompt = build_zero_shot_prompt(s)
        t0 = time.perf_counter()
        if caller_override is not None:
            raw_reply = caller_override(prompt)
        elif dry_run:
            sim = predict_sample(s)
            raw_reply = json.dumps({
                "label": sim["label"],
                "amount": sim["amount"],
                "merchant": sim["merchant"],
                "account": sim["account"],
            })
        else:
            try:
                raw_reply = _call_provider_with_retry(provider, prompt, active_model, api_key)
            except Exception:
                if model is None and fallback_model and active_model != fallback_model:
                    active_model = fallback_model
                    raw_reply = _call_provider_with_retry(provider, prompt, active_model, api_key)
                else:
                    raise
            if request_delay_s > 0 and idx < len(samples) - 1:
                time.sleep(request_delay_s)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        parsed_pred, ok = parse_llm_json_response(raw_reply, s.task_type)
        if not ok:
            parse_failures += 1
        preds.append(parsed_pred)

    metrics = evaluate_predictions(samples, preds)
    sorted_lat = sorted(latencies_ms)
    cost_usd = ESTIMATED_COST_PER_1M_USD[provider]
    cost_inr = round(cost_usd * USD_TO_INR, 2)
    json_fail_rate = round(parse_failures / max(1, len(samples)), 4)
    disp_prefix = PROVIDER_DISPLAY_NAMES.get(provider, provider.capitalize())

    entry = {
        "provider": provider,
        "model": active_model,
        "display_name": f"{disp_prefix} ({active_model})",
        "status": "ok",
        "evaluated_samples": len(samples),
        "eval_count": len(samples),
        "is_dry_run": dry_run,
        "notif_f1": metrics["notification_macro_f1"],
        "spam_fpr": metrics["notification_spam_fpr"],
        "voice_f1": metrics["voice_macro_f1"],
        "amount_em": metrics["amount_exact_match"],
        "merchant_f1": metrics["merchant_entity_f1"],
        "p50_ms": _percentile(sorted_lat, 50.0),
        "p95_ms": _percentile(sorted_lat, 95.0),
        "json_fail_rate": json_fail_rate,
        "json_parse_failure_rate": json_fail_rate,
        "est_usd_per_1m": cost_usd,
        "est_inr_per_1m": cost_inr,
        "est_cost_1m_usd": cost_usd,
        "est_cost_1m_inr": cost_inr,
        "composite_score": compute_composite_score(metrics),
        "metrics": metrics,
    }
    _save_benchmark_entries(out_path, eval_path, [entry])
    return entry


def run_all_providers(
    *,
    eval_path: Path = DEFAULT_EVAL_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    limit: int = 100,
    dry_run: bool = False,
    request_delay_s: float = 0.25,
) -> list[dict[str, Any]]:
    """Run every configured provider (env key present, or all in dry-run) with error isolation."""
    results: list[dict[str, Any]] = []
    for prov in ("groq", "gemini", "nvidia"):
        env_var = PROVIDER_ENV_VARS[prov]
        key_val = os.environ.get(env_var, "").strip()
        if not dry_run and not key_val:
            continue
        try:
            entry = run_llm_benchmark(
                provider=prov,
                eval_path=eval_path,
                out_path=out_path,
                limit=limit,
                dry_run=dry_run,
                request_delay_s=request_delay_s,
            )
            results.append(entry)
        except Exception as exc:
            err_entry = {
                "provider": prov,
                "model": DEFAULT_MODELS[prov],
                "display_name": f"{PROVIDER_DISPLAY_NAMES[prov]} ({DEFAULT_MODELS[prov]})",
                "status": "error",
                "evaluated_samples": 0,
                "eval_count": 0,
                "is_dry_run": dry_run,
                "error": scrub_secrets(str(exc), [key_val]),
            }
            _save_benchmark_entries(out_path, eval_path, [err_entry])
            results.append(err_entry)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Cloud LLMs (Groq / Gemini / NVIDIA NIM) on frozen eval_hard.jsonl."
    )
    parser.add_argument("--provider", choices=["groq", "gemini", "nvidia", "all"], default="all")
    parser.add_argument("--model", default=None, help="Override provider default model.")
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true", help="Run offline simulation without API keys.")
    args = parser.parse_args()

    if args.provider == "all":
        results = run_all_providers(
            eval_path=args.eval_path,
            out_path=args.out,
            limit=args.limit,
            dry_run=args.dry_run,
        )
        print(json.dumps({"models": results}, indent=2, ensure_ascii=False))
    else:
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
