"""Deterministic PII-free synthetic dataset generator for Indian UPI/Bank SMS & Hinglish expenses."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from src.schema import SYSTEM_PROMPT, ExpenseExtraction

DEFAULT_TRAIN_COUNT = 1200
DEFAULT_EVAL_COUNT = 200
DEFAULT_SEED = 42

BANKS = ["HDFC Bank", "SBI", "ICICI Bank", "Axis Bank", "Kotak Bank"]
ACCOUNT_HINTS = [
    "XX1042",
    "XX2389",
    "XX4412",
    "XX5190",
    "XX6734",
    "XX7821",
    "XX8812",
    "XX9034",
]
CARD_HINTS = ["XX3104", "XX4920", "XX6018", "XX7741", "XX9512"]
DATES = ["12-12-26", "13-12-26", "14-11-26", "05-12-26", "28-11-26", "01-12-26"]

MERCHANTS_BY_CATEGORY: dict[str, list[tuple[str, str]]] = {
    "Food": [
        ("Zomato", "zomato.order@okaxis"),
        ("Swiggy", "swiggy.pay@okicici"),
        ("Domino's Pizza", "dominos@ybl"),
        ("Chai Point", "chaipoint@okhdfcbank"),
        ("Haldiram's", "haldirams@paytm"),
        ("Starbucks India", "starbucks@okaxis"),
        ("Biryani Blues", "biryaniblues@ybl"),
    ],
    "Groceries": [
        ("Blinkit", "blinkit.grofers@okaxis"),
        ("Zepto", "zepto.pay@okicici"),
        ("BigBasket", "bigbasket@ybl"),
        ("DMart Ready", "dmart@paytm"),
        ("Local Kirana", "local.kirana@okhdfcbank"),
        ("Mother Dairy", "motherdairy@ybl"),
    ],
    "Transport": [
        ("Uber India", "uber.india@okaxis"),
        ("Ola Cabs", "ola.money@ybl"),
        ("Rapido", "rapido.pay@okicici"),
        ("Delhi Metro", "dmrc.smart@paytm"),
        ("IRCTC", "irctc.rail@okhdfcbank"),
        ("IndianOil Petrol", "indianoil@ybl"),
    ],
    "Shopping": [
        ("Amazon India", "amazon.pay@okaxis"),
        ("Flipkart", "flipkart.upi@okicici"),
        ("Myntra", "myntra@ybl"),
        ("Nykaa", "nykaa.pay@paytm"),
        ("Croma Retail", "croma@okhdfcbank"),
    ],
    "Bills": [
        ("Airtel Prepaid", "airtel.bill@okaxis"),
        ("Jio Fiber", "jiofiber@ybl"),
        ("BSES Rajdhani", "bses.power@okicici"),
        ("Tata Power", "tatapower@paytm"),
        ("Indane Gas", "indane.lpg@okhdfcbank"),
    ],
    "Health": [
        ("Apollo Pharmacy", "apollo.pharma@okaxis"),
        ("PharmEasy", "pharmeasy@ybl"),
        ("1mg Tata", "tata1mg@okicici"),
        ("Shree Balaji Medical", "balaji.med@paytm"),
    ],
    "Entertainment": [
        ("BookMyShow", "bookmyshow@okaxis"),
        ("Netflix India", "netflix@ybl"),
        ("Spotify India", "spotify@okicici"),
        ("PVR Cinemas", "pvrcinemas@paytm"),
    ],
    "Education": [
        ("Coursera", "coursera@okaxis"),
        ("Unacademy", "unacademy@ybl"),
        ("Crossword Books", "crossword@okicici"),
    ],
}

EVAL_ONLY_MERCHANTS: dict[str, list[tuple[str, str]]] = {
    "Food": [
        ("Bistro Express", "bistro.exp@okaxis"),
        ("Gupta Sweets", "guptasweets@ybl"),
        ("Sagar Ratna", "sagarratna@okicici"),
    ],
    "Groceries": [
        ("Sharma Kirana Store", "sharmakirana@paytm"),
        ("Instamart", "instamart@okhdfcbank"),
    ],
    "Transport": [
        ("Namma Yatri", "nammayatri@okaxis"),
        ("HPCL Fuel Station", "hpcl.fuel@ybl"),
    ],
    "Health": [
        ("Wellness Forever", "wellness.med@okicici"),
        ("MedPlus Mart", "medplus@paytm"),
    ],
    "Shopping": [
        ("Ajio Fashion", "ajio.pay@okaxis"),
        ("Decathlon India", "decathlon@ybl"),
    ],
}

P2P_SENDERS = [
    "Rohan Verma",
    "Priya Sharma",
    "Amitabh Gupta",
    "Neha Iyer",
    "Vikram Nair",
    "Karan Malhotra",
    "Sneha Joshi",
    "Ananya Das",
]

PII_PHONE_RE = re.compile(r"(?<!\d)[6-9]\d{9}(?!\d)")
PII_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
PII_AADHAAR_RE = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")


def _format_indian_amount(amount: float, rng: random.Random, force_comma: bool = False) -> str:
    """Format amount with optional Indian/standard commas and decimals."""
    if amount >= 1000 and (force_comma or rng.random() < 0.55):
        if amount == int(amount) and rng.random() < 0.35:
            return f"{int(amount):,}"
        return f"{amount:,.2f}"
    if amount == int(amount) and rng.random() < 0.4:
        return f"{int(amount)}"
    return f"{amount:.2f}"


def _sample_amount(rng: random.Random, low: float = 25.0, high: float = 4500.0) -> float:
    """Sample realistic expense amount."""
    base = rng.uniform(low, high)
    if rng.random() < 0.45:
        return float(int(round(base)))
    return round(base, 2)


def _utr(rng: random.Random) -> str:
    """Generate a synthetic 12-digit UTR starting with 1-5 (never triggers 10-digit phone regex)."""
    prefix = rng.choice(["1", "2", "3", "4", "5"])
    rest = "".join(str(rng.randint(0, 9)) for _ in range(11))
    return f"{prefix}{rest}"


def _otp_code(rng: random.Random) -> str:
    return str(rng.randint(100000, 999999))


def _make_record(
    record_id: str,
    split: str,
    domain: str,
    raw_input: str,
    expected: ExpenseExtraction,
) -> dict[str, Any]:
    """Validate expected output with Pydantic and return ChatML JSONL record."""
    canonical = expected.to_canonical_json()
    return {
        "id": record_id,
        "split": split,
        "domain": domain,
        "raw_input": raw_input,
        "expected": expected.to_canonical_dict(),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": raw_input},
            {"role": "assistant", "content": canonical},
        ],
    }


def _gen_bank_debit(rng: random.Random, is_eval: bool) -> tuple[str, str, ExpenseExtraction]:
    pool = EVAL_ONLY_MERCHANTS if is_eval else MERCHANTS_BY_CATEGORY
    category = rng.choice(list(pool.keys()))
    merchant, vpa = rng.choice(pool[category])
    bank = rng.choice(BANKS)
    acct = rng.choice(ACCOUNT_HINTS)
    date = rng.choice(DATES)
    amount = _sample_amount(rng, 45.0, 4800.0)
    amt_str = _format_indian_amount(amount, rng, force_comma=is_eval and amount >= 1000)
    bal = _format_indian_amount(_sample_amount(rng, 2500.0, 65000.0), rng, force_comma=True)
    utr = _utr(rng)

    style = rng.randint(0, 4)
    if style == 0:
        # HDFC/Axis classic UPI debit with Avl Bal trap
        text = (
            f"{bank}: Rs. {amt_str} debited from A/c {acct} on {date} "
            f"to VPA {vpa} ({merchant}). UPI Ref {utr}. Avl Bal Rs. {bal}."
        )
        mode = "UPI"
    elif style == 1:
        # SBI currency-less UPI debit
        text = (
            f"Dear UPI user A/c {acct} debited by {amt_str} on date {date} "
            f"trf to {merchant} Refno {utr}. If not u? call bank."
        )
        mode = "UPI"
    elif style == 2:
        # ICICI card spend
        card = rng.choice(CARD_HINTS)
        text = (
            f"INR {amt_str} spent on {bank} Card {card} at {merchant} on {date}. "
            f"Avl Limit: INR {bal}."
        )
        acct = card
        mode = "Card"
    elif style == 3:
        # Kotak / NetBanking or Wallet
        text = (
            f"Sent Rs.{amt_str} from {bank} A/c {acct} to {merchant} via NetBanking "
            f"on {date}. Ref {utr}. Bal: Rs {bal}."
        )
        mode = "NetBanking"
    else:
        # PhonePe / GPay / Paytm app notification
        app = rng.choice(["PhonePe", "GPay", "Paytm"])
        text = (
            f"Paid ₹{amt_str} to {merchant} ({vpa}) using {app} "
            f"from {bank} {acct}. Txn ID {utr}."
        )
        mode = "UPI"

    expected = ExpenseExtraction(
        is_transaction=True,
        type="debit",
        amount=amount,
        currency="INR",
        merchant=merchant,
        category=category,
        payment_mode=mode,
        account_hint=acct,
        confidence=0.96,
    )
    return "bank_upi_debit", text, expected


def _gen_credit_or_salary(rng: random.Random, is_eval: bool) -> tuple[str, str, ExpenseExtraction]:
    bank = rng.choice(BANKS)
    acct = rng.choice(ACCOUNT_HINTS)
    date = rng.choice(DATES)
    utr = _utr(rng)

    if rng.random() < 0.35:
        amount = _sample_amount(rng, 18000.0, 95000.0)
        amt_str = _format_indian_amount(amount, rng, force_comma=True)
        employer = rng.choice(["Acme Tech Pvt Ltd", "FinEdge Systems", "CloudWorks India", "Nova Labs"])
        text = (
            f"{bank}: Salary of Rs. {amt_str} credited to A/c {acct} on {date} "
            f"via NEFT from {employer}. Ref {utr}."
        )
        expected = ExpenseExtraction(
            is_transaction=True,
            type="credit",
            amount=amount,
            currency="INR",
            merchant=employer,
            category="Salary",
            payment_mode="BankTransfer",
            account_hint=acct,
            confidence=0.97,
        )
        return "bank_salary_credit", text, expected

    sender = rng.choice(P2P_SENDERS)
    amount = _sample_amount(rng, 100.0, 5000.0)
    amt_str = _format_indian_amount(amount, rng, force_comma=is_eval and amount >= 1000)
    bal = _format_indian_amount(_sample_amount(rng, 5000.0, 80000.0), rng, force_comma=True)
    if rng.random() < 0.5:
        text = (
            f"A/c {acct} is credited with INR {amt_str} on {date} by {sender} "
            f"via UPI Ref {utr}. Avl Bal INR {bal}."
        )
        mode = "UPI"
    else:
        text = (
            f"Received ₹{amt_str} from {sender} on {rng.choice(['GPay', 'PhonePe', 'Paytm'])} "
            f"to {bank} {acct}. Ref {utr}."
        )
        mode = "UPI"

    expected = ExpenseExtraction(
        is_transaction=True,
        type="credit",
        amount=amount,
        currency="INR",
        merchant=sender,
        category="Transfer",
        payment_mode=mode,
        account_hint=acct,
        confidence=0.95,
    )
    return "bank_p2p_credit", text, expected


def _gen_refund(rng: random.Random, is_eval: bool) -> tuple[str, str, ExpenseExtraction]:
    pool = EVAL_ONLY_MERCHANTS if is_eval else MERCHANTS_BY_CATEGORY
    cat = rng.choice(["Shopping", "Food", "Transport"])
    if cat not in pool:
        cat = rng.choice(list(pool.keys()))
    merchant, _ = rng.choice(pool[cat])
    bank = rng.choice(BANKS)
    acct = rng.choice(ACCOUNT_HINTS)
    date = rng.choice(DATES)
    amount = _sample_amount(rng, 75.0, 3200.0)
    amt_str = _format_indian_amount(amount, rng, force_comma=True)
    utr = _utr(rng)

    style = rng.randint(0, 2)
    if style == 0:
        text = (
            f"Refund of Rs. {amt_str} from {merchant} has been credited to {bank} A/c {acct} "
            f"on {date}. Ref {utr}."
        )
        mode = "UPI"
    elif style == 1:
        text = (
            f"{merchant} cancellation refund of INR {amt_str} processed to Card {acct} "
            f"on {date}. Will reflect in 2-3 days."
        )
        mode = "Card"
    else:
        text = f"Paytm Wallet: Cashback/Refund of ₹{amt_str} received from {merchant}. Txn {utr}."
        mode = "Wallet"
        acct = None

    expected = ExpenseExtraction(
        is_transaction=True,
        type="refund",
        amount=amount,
        currency="INR",
        merchant=merchant,
        category="Refund",
        payment_mode=mode,
        account_hint=acct,
        confidence=0.94,
    )
    return "refund", text, expected


def _gen_hinglish_voice(rng: random.Random, is_eval: bool) -> tuple[str, str, ExpenseExtraction]:
    pool = EVAL_ONLY_MERCHANTS if is_eval else MERCHANTS_BY_CATEGORY
    cat = rng.choice(list(pool.keys()))
    merchant, _ = rng.choice(pool[category := cat])
    amount = _sample_amount(rng, 30.0, 2500.0)
    amt_str = _format_indian_amount(amount, rng)
    time_word = rng.choice(["aaj subah", "kal raat", "abhi", "dopahar mein", "shaam ko"])
    mode_phrase, mode = rng.choice(
        [
            ("gpay se", "UPI"),
            ("phonepe pe", "UPI"),
            ("paytm se", "UPI"),
            ("upi se", "UPI"),
            ("card se", "Card"),
            ("cash diya", "Cash"),
        ]
    )

    if rng.random() < 0.14:
        # Hinglish credit / refund voice log
        sender = rng.choice(P2P_SENDERS).split()[0]
        if rng.random() < 0.5:
            text = f"{time_word} {sender} ne {amt_str} rupaye wapas bheje upi pe"
            expected = ExpenseExtraction(
                is_transaction=True,
                type="credit",
                amount=amount,
                currency="INR",
                merchant=sender,
                category="Transfer",
                payment_mode="UPI",
                account_hint=None,
                confidence=0.90,
            )
            return "hinglish_credit", text, expected

        text = f"{merchant} se {amt_str} ka refund aa gaya aaj"
        expected = ExpenseExtraction(
            is_transaction=True,
            type="refund",
            amount=amount,
            currency="INR",
            merchant=merchant,
            category="Refund",
            payment_mode="UPI",
            account_hint=None,
            confidence=0.91,
        )
        return "hinglish_refund", text, expected

    templates = [
        f"{time_word} {merchant} pe {amt_str} uda diye {mode_phrase}",
        f"{merchant} se {amt_str} rupaye ka saman mangwaya {mode_phrase}",
        f"bhai {merchant} ko {amt_str} rs bheja {mode_phrase}",
        f"{time_word} {merchant} mein {amt_str} kharch hue {mode_phrase}",
        f"{merchant} ka bill {amt_str} pay kiya {mode_phrase}",
    ]
    if is_eval:
        templates.extend(
            [
                f"arre {time_word} {merchant} pe {amt_str} lag gaye {mode_phrase}",
                f"{merchant} pe Rs {amt_str} diye {time_word} {mode_phrase}",
            ]
        )

    text = rng.choice(templates)
    expected = ExpenseExtraction(
        is_transaction=True,
        type="debit",
        amount=amount,
        currency="INR",
        merchant=merchant,
        category=category,
        payment_mode=mode,
        account_hint=None,
        confidence=0.91,
    )
    return "hinglish_voice", text, expected


def _gen_ignore_trap(rng: random.Random, is_eval: bool) -> tuple[str, str, ExpenseExtraction]:
    bank = rng.choice(BANKS)
    acct = rng.choice(ACCOUNT_HINTS)
    otp = _otp_code(rng)
    amt_str = _format_indian_amount(_sample_amount(rng, 200.0, 9500.0), rng, force_comma=True)
    bal_str = _format_indian_amount(_sample_amount(rng, 5000.0, 90000.0), rng, force_comma=True)

    trap_kind = rng.randint(0, 4)
    if trap_kind == 0:
        # OTP trap with currency amount inside!
        text = (
            f"{otp} is your OTP for {bank} txn of Rs. {amt_str} at Amazon. "
            f"Valid for 5 mins. Do NOT share with anyone."
        )
        domain = "trap_otp"
    elif trap_kind == 1:
        # Quick-commerce / food catalog promo notification with @ Rs. X
        item = rng.choice(
            [
                "RiteBite Choco Berry Bar (50 gm)",
                "Classic Cold Coffee (250 ml)",
                "Masala Paneer Roll (1 pc)",
                "Organic Alphonso Mango (1 kg)",
            ]
        )
        promo_amt = rng.choice(["69", "99", "149", "199"])
        app = rng.choice(["Zepto", "Blinkit", "Swiggy", "Zomato"])
        text = (
            f"{app}: When energy dips, munch on this! Buy {item} @ Rs. {promo_amt}. "
            f"Order now & get flat 20% off!"
        )
        domain = "trap_promo_catalog"
    elif trap_kind == 2:
        # Pre-approved credit card / loan offer
        limit = rng.choice(["1,50,000", "2,50,000", "5,00,000"])
        text = (
            f"Congrats! Pre-approved {bank} Credit Card with limit Rs. {limit} waiting for you. "
            f"Apply today with zero joining fee."
        )
        domain = "trap_promo_offer"
    elif trap_kind == 3:
        # Balance alert / statement reminder
        text = (
            f"Avl Bal in {bank} A/c {acct} as on {rng.choice(DATES)} is INR {bal_str}. "
            f"Download statement via mobile app."
        )
        domain = "trap_balance_alert"
    else:
        # Failed / declined transaction
        text = (
            f"{bank}: Transaction of Rs. {amt_str} on A/c {acct} at Flipkart FAILED "
            f"due to incorrect UPI PIN. No amount debited."
        )
        domain = "trap_failed_txn"

    if is_eval and rng.random() < 0.25:
        # Truncated malformed SMS missing amount completely
        text = f"{bank}: Your A/c {acct} is debited for Rs."
        domain = "trap_malformed_no_amount"

    expected = ExpenseExtraction(
        is_transaction=False,
        type="ignore",
        amount=None,
        currency="INR",
        merchant=None,
        category=None,
        payment_mode=None,
        account_hint=None,
        confidence=0.97,
    )
    return domain, text, expected


def _gen_malformed_truncated_debit(rng: random.Random) -> tuple[str, str, ExpenseExtraction]:
    """Generate truncated/noisy SMS that still has a valid amount and bank debit cue."""
    bank = rng.choice(BANKS)
    acct = rng.choice(ACCOUNT_HINTS)
    amount = _sample_amount(rng, 50.0, 2200.0)
    amt_str = _format_indian_amount(amount, rng, force_comma=True)
    text = rng.choice(
        [
            f"{bank}: Rs {amt_str} debited from A/c {acct} on {rng.choice(DATES)} at ZOM...",
            f"INR {amt_str} spent on {bank} Card {acct} at",
            f"A/c {acct} debited by {amt_str} trf to MERCH...",
        ]
    )
    expected = ExpenseExtraction(
        is_transaction=True,
        type="debit",
        amount=amount,
        currency="INR",
        merchant=None,
        category="Other",
        payment_mode="Card" if "Card" in text else "UPI",
        account_hint=acct,
        confidence=0.82,
    )
    return "malformed_truncated_debit", text, expected


def _assert_no_pii(text: str) -> None:
    if PII_PHONE_RE.search(text):
        raise ValueError(f"Synthetic text triggered 10-digit phone PII guard: {text}")
    if PII_PAN_RE.search(text):
        raise ValueError(f"Synthetic text triggered PAN PII guard: {text}")
    if PII_AADHAAR_RE.search(text):
        raise ValueError(f"Synthetic text triggered Aadhaar PII guard: {text}")


def generate_split(
    count: int,
    split: str,
    rng: random.Random,
    seen_inputs: set[str],
    is_eval: bool = False,
) -> list[dict[str, Any]]:
    """Generate `count` unique, PII-free records for `split`."""
    records: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = count * 30

    while len(records) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"Exceeded max attempts generating {split} dataset ({len(records)}/{count})")

        roll = rng.random()
        if is_eval and roll < 0.08:
            domain, raw_input, expected = _gen_malformed_truncated_debit(rng)
        elif roll < 0.42:
            domain, raw_input, expected = _gen_bank_debit(rng, is_eval=is_eval)
        elif roll < 0.56:
            domain, raw_input, expected = _gen_credit_or_salary(rng, is_eval=is_eval)
        elif roll < 0.66:
            domain, raw_input, expected = _gen_refund(rng, is_eval=is_eval)
        elif roll < 0.84:
            domain, raw_input, expected = _gen_hinglish_voice(rng, is_eval=is_eval)
        else:
            domain, raw_input, expected = _gen_ignore_trap(rng, is_eval=is_eval)

        norm_key = re.sub(r"\s+", " ", raw_input.strip().lower())
        if norm_key in seen_inputs:
            continue
        _assert_no_pii(raw_input)
        seen_inputs.add(norm_key)

        record_id = f"{split}_{len(records) + 1:04d}"
        records.append(_make_record(record_id, split, domain, raw_input, expected))

    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write records to UTF-8 (no BOM) JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_datasets(
    out_dir: Path,
    train_count: int = DEFAULT_TRAIN_COUNT,
    eval_count: int = DEFAULT_EVAL_COUNT,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate disjoint train and eval JSONL datasets."""
    rng = random.Random(seed)
    seen_inputs: set[str] = set()
    train_records = generate_split(train_count, "train", rng, seen_inputs, is_eval=False)
    eval_records = generate_split(eval_count, "eval", rng, seen_inputs, is_eval=True)

    write_jsonl(out_dir / "train.jsonl", train_records)
    write_jsonl(out_dir / "eval.jsonl", eval_records)
    return train_records, eval_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ExpenseFlow SLM train/eval JSONL datasets.")
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Output directory")
    parser.add_argument("--train-count", type=int, default=DEFAULT_TRAIN_COUNT)
    parser.add_argument("--eval-count", type=int, default=DEFAULT_EVAL_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    train_records, eval_records = generate_datasets(
        out_dir=args.out_dir,
        train_count=args.train_count,
        eval_count=args.eval_count,
        seed=args.seed,
    )
    print(f"Generated {len(train_records)} train rows -> {args.out_dir / 'train.jsonl'}")
    print(f"Generated {len(eval_records)} eval rows -> {args.out_dir / 'eval.jsonl'}")


if __name__ == "__main__":
    main()
