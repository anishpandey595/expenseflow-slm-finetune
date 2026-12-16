"""Seeded deterministic dataset generator for v2-mobile-encoder.

Enforces strict template-family disjointness between ``train.jsonl`` (25,000 rows)
and ``eval_hard.jsonl`` (1,000 Out-of-Distribution adversarial rows), plus 0 exact/
normalized text overlap and 0 real PII.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from src.bio_tagger import tag_entities
from src.schema import EdgeTrainingSample

TRAIN_COUNT = 25_000
EVAL_COUNT = 1_000
TRAIN_SEED = 202601
EVAL_SEED = 202602
FROZEN_EVAL_SHA256 = "0cb557dbeb86d3847dbdf1db6370c9953f742cbf8e95c1e935004d28b9c83123"

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

# Disjoint entity pools between train and eval_hard
_TRAIN_MERCHANTS = [
    "Swiggy",
    "Zomato",
    "Zepto",
    "Blinkit",
    "BigBasket",
    "Amazon Pay",
    "Flipkart",
    "Uber India",
    "Ola Cabs",
    "Rapido",
    "Blue Tokai",
    "Chaayos",
    "DMart",
    "Reliance Fresh",
    "Apollo Pharmacy",
    "1mg",
    "BookMyShow",
    "IRCTC",
    "Metro Rail",
    "Local Kirana",
    "Gupta Dairy",
    "Sharma Sweets",
    "Verma Medical",
    "Chai Point",
    "Bistro Cafe",
    "Airtel",
    "Tata Play",
    "BESCOM",
    "Mahanagar Gas",
    "Netflix",
    "YouTube Premium",
    "Apple Services",
    "Google Play",
    "Decathlon",
    "Croma",
]

# Entity-agnostic synthetic train-only merchants (1-word, 2-word, 3-word, alphanumeric)
# Strictly disjoint from _EVAL_MERCHANTS so BIO head learns syntactic boundaries.
_SYNTHETIC_TRAIN_MERCHANTS = [
    "KiranMart",
    "FreshBasket",
    "ChaiSutta",
    "MedPlus24",
    "QuickBite",
    "MetroKart",
    "BakeHouse",
    "BookStore",
    "FuelStation",
    "LaundryHub",
    "Sai Krupa",
    "Om Electronics",
    "Balaji Traders",
    "Royal Bakery",
    "Green Leaf",
    "Star Mobile",
    "City Optics",
    "Metro Fresh",
    "Desi Tadka",
    "Smart Mart",
    "Shree Ram Stores",
    "New Delhi Sweets",
    "Patel General Store",
    "Maa Durga Dairy",
    "Apex Auto Care",
    "Cafe 24x7",
    "Store99",
    "Mart 360",
    "Studio 11",
    "Bazaar 24",
]
_ALL_TRAIN_MERCHANTS = _TRAIN_MERCHANTS + _SYNTHETIC_TRAIN_MERCHANTS

_EVAL_MERCHANTS = [
    "Swiggy Instamart",
    "Zepto Marketplace",
    "Blinkit Express",
    "Zomato Gold",
    "Pankaj Sehgal",
    "Ramesh Kirana Store",
    "Kaveri Medicals",
    "Nandini Milk Booth",
    "Sagar Ratna",
    "Haldiram",
    "Third Wave Coffee",
    "Nykaa",
    "Myntra",
    "Urban Company",
    "Pharmeasy",
    "Spotify",
    "JioFiber",
    "Tata Power",
    "Indane Gas",
    "Fastag NHAI",
    "MakeMyTrip",
    "RedBus",
    "PVR Inox",
    "Lenskart",
    "Cult Fit",
    "Kiran Tea Stall",
    "Shree Ganesh Mart",
    "Anand Bakery",
]

_TRAIN_PERSONS = [
    "Rahul",
    "Priya",
    "Amit",
    "Neha",
    "Vikram",
    "Sneha",
    "Karan",
    "Pooja",
    "Arjun",
    "Divya",
    "Suresh",
    "Kavita",
    "Deepak",
    "Anjali",
    "Manish",
    "Ritu",
]

_EVAL_PERSONS = [
    "Rohan",
    "Siddharth",
    "Meera",
    "Tarun",
    "Nisha",
    "Gaurav",
    "Shreya",
    "Harsh",
    "Komal",
    "Varun",
]

_TRAIN_BANKS = ["HDFC", "Axis", "Kotak", "PNB", "BOB", "Union Bank", "IndusInd", "SBI"]
_EVAL_BANKS = [
    "Jupiter",
    "Slice",
    "Fi Money",
    "Federal Bank",
    "Canara Bank",
    "IDFC FIRST",
    "Saraswat Bank",
]

_TRAIN_ACCOUNTS = ["X1042", "XX3319", "X5580", "XX7214", "X8823", "XX9401", "X2195", "XX6037"]
_EVAL_ACCOUNTS = ["X3266", "XX4821", "XX1092", "X9914", "XX5308", "X4471"]

_DATES = [
    "14Dec26",
    "15-Dec-26",
    "16/12/26",
    "12Dec26",
    "10-Dec-26",
    "08/12/26",
    "05Dec26",
    "03-Dec-26",
]


def normalize_text(text: str) -> str:
    """Normalize text for strict train/eval overlap checking."""
    return " ".join(text.lower().split())


def _format_amount(val: float, style: str) -> str:
    if style == "int" and val.is_integer():
        return str(int(val))
    if style == "comma":
        if val >= 1000:
            return f"{int(val):,}" if val.is_integer() else f"{val:,.2f}"
        return f"{val:.2f}"
    if style == "dec2":
        return f"{val:.2f}"
    return str(int(val)) if val.is_integer() else f"{val:.2f}"


def _random_amount(rng: random.Random, low: int = 20, high: int = 9500) -> float:
    base = rng.randint(low, high)
    if rng.random() < 0.35:
        return round(base + rng.choice([0.0, 0.50, 0.25, 0.75, 0.90]), 2)
    return float(base)


def _random_ref(rng: random.Random) -> str:
    # 12-digit UPI Refno (never 10-digit phone number)
    return str(rng.randint(600000000000, 699999999999))


def _random_otp(rng: random.Random) -> str:
    return str(rng.randint(100000, 999999))


def _build_sample(
    *,
    sample_id: str,
    task_type: str,
    language: str,
    channel: str,
    text: str,
    label: str,
    amount_val: Optional[float],
    amount_str: Optional[str],
    merchant: Optional[str],
    account: Optional[str],
    template_family: str,
    is_adversarial: bool = False,
    trap_type: Optional[str] = None,
) -> EdgeTrainingSample:
    is_spam = task_type == "notification" and label == "SPAM_PROMO_OTP"
    tokens, bio_tags = tag_entities(
        text,
        amount=None if is_spam else (amount_str if amount_str is not None else amount_val),
        merchant=None if is_spam else merchant,
        account=None if is_spam else account,
        is_spam=is_spam,
    )
    return EdgeTrainingSample(
        id=sample_id,
        task_type=task_type,
        language=language,
        channel=channel,
        text=text,
        label=label,
        tokens=tokens,
        bio_tags=bio_tags,
        amount=None if is_spam else amount_val,
        merchant=None if is_spam else merchant,
        account=None if is_spam else account,
        is_adversarial=is_adversarial,
        trap_type=trap_type,
        template_family=template_family,
    )


# ---------------------------------------------------------------------------
# TRAIN GENERATORS (train_* template families only)
# ---------------------------------------------------------------------------

def _generate_train_notification(
    rng: random.Random, sample_id: str, label: str, language: str
) -> EdgeTrainingSample:
    bank = rng.choice(_TRAIN_BANKS)
    acc = rng.choice(_TRAIN_ACCOUNTS)
    merch = rng.choice(_ALL_TRAIN_MERCHANTS)
    person = rng.choice(_TRAIN_PERSONS)
    date = rng.choice(_DATES)
    ref = _random_ref(rng)
    amt_val = _random_amount(rng, 25, 8500)
    amt_str = _format_amount(amt_val, rng.choice(["int", "comma", "dec2"]))
    decoy_bal = f"{rng.randint(11000, 49000):,}.00"
    decoy_cb = str(rng.choice([50, 75, 100, 125]))
    if float(decoy_cb) == amt_val:
        decoy_cb = "175"

    if label == "EXPENSE":
        if language == "en":
            app = rng.choice(["Google Pay", "PhonePe", "Paytm"])
            app_merch = rng.choice(["Zepto", "Blinkit", "Swiggy", "Zomato"])
            curr = rng.choice(["Rs.", "INR", "₹"])
            specs = [
                ("train_notif_sbi_currencyless", "bank_sms", f"Dear UPI user A/C {acc} debited by {amt_val:.2f} on date {date} trf to {merch} Refno {ref}", merch, acc, True, "sbi_currencyless_debit"),
                ("train_notif_icici_trap", "bank_sms", f"ICICI Bank Acct {acc} debited for Rs {amt_str} on {date}; {merch} credited. UPI:{ref}", merch, acc, True, "icici_own_debit_merch_credit"),
                ("train_notif_exp_en_card_bal", "bank_sms", f"{curr} {amt_str} spent on {bank} Card {acc} at {merch} on {date}. Avl Bal Rs {decoy_bal}", merch, acc, False, None),
                ("train_notif_exp_en_bal_first", "bank_sms", f"Available balance Rs {decoy_bal} after {curr} {amt_str} paid to {merch} from {bank} {acc}", merch, acc, True, "train_bal_first"),
                ("train_notif_exp_en_cb_first", "commerce_push", f"Earn Rs {decoy_cb} cashback on next order! Charged Rs {amt_str} at {merch} via {bank}", merch, None, True, "train_cb_first"),
                ("train_notif_exp_en_upi_gpay", "upi_push", f"Paid {curr}{amt_str} to {merch} via Google Pay from {acc}", merch, acc, False, None),
                ("train_notif_exp_en_upi_phonepe", "upi_push", f"Sent {curr} {amt_str} to {merch} using PhonePe ({acc}) Ref {ref}", merch, acc, False, None),
                ("train_notif_exp_en_upi_paytm", "upi_push", f"Paytm UPI: Rs {amt_str} deducted for {merch} on {date}", merch, None, False, None),
                ("train_notif_exp_en_commerce_order", "commerce_push", f"Order confirmed! Paid ₹{amt_str} on {app_merch} for order #{rng.randint(1000,9999)}", app_merch, None, False, None),
                ("train_notif_exp_en_commerce_charged", "commerce_push", f"Your {merch} purchase of {curr} {amt_str} was charged to {bank} {acc}", merch, acc, False, None),
                ("train_notif_exp_en_bought", "commerce_push", f"Bought items worth Rs {amt_str} at {merch} via {app} on {date}", merch, None, False, None),
                ("train_notif_exp_en_deducted_acct", "bank_sms", f"{bank} Acct {acc} deducted {curr} {amt_str} towards {merch} on {date}", merch, acc, False, None),
                ("train_notif_exp_en_typo_pd", "bank_sms", f"{bank} {acc}: pd {amt_str} to {merch} ref {ref}", merch, acc, True, None),
                ("train_notif_exp_en_autopay_success", "bank_sms", f"Autopay successful: Rs {amt_str} debited for {merch} on {bank} {acc}", merch, acc, False, None),
                ("train_notif_exp_en_short_dr", "bank_sms", f"{bank} {acc} dr. {amt_str} @ {merch} txn {ref}", merch, acc, True, None),
                ("train_notif_exp_en_short_trfd", "bank_sms", f"trfd {amt_str} frm {acc} to {merch} on {date}", merch, acc, True, None),
                ("train_notif_exp_en_lower_spent", "bank_sms", f"spent rs {amt_str} on {merch} via {bank} {acc}", merch, acc, True, None),
                ("train_notif_exp_en_lower_paid", "upi_push", f"paid {amt_str} to {merch} using {app} {acc}", merch, acc, True, None),
                ("train_notif_exp_en_abbrev_amt", "bank_sms", f"{bank} acct {acc} debited inr {amt_str} {merch} {date}", merch, acc, True, None),
                ("train_notif_exp_en_upi_short", "upi_push", f"upi txn {amt_str} debited for {merch} ({acc})", merch, acc, True, None),
                ("train_notif_exp_en_card_swiped", "bank_sms", f"Card {acc} swiped for {amt_str} at {merch} ({bank})", merch, acc, False, None),
                ("train_notif_exp_en_pos_txn", "bank_sms", f"POS purchase Rs {amt_str} at {merch} on {bank} {acc}", merch, acc, False, None),
            ]
            fam, ch, text, m_ent, a_ent, is_adv, t_type = rng.choice(specs)
            a_str = f"{amt_val:.2f}" if fam == "train_notif_sbi_currencyless" else amt_str
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="en", channel=ch,
                text=text, label="EXPENSE", amount_val=amt_val, amount_str=a_str,
                merchant=m_ent, account=a_ent, template_family=fam,
                is_adversarial=is_adv, trap_type=t_type,
            )

        specs = [
            ("train_notif_hinglish_sms", "bank_sms", f"Aapke {bank} A/c {acc} se Rs.{amt_str} {merch} ko UPI se transfer hue Ref {ref}", merch, acc, False),
            ("train_notif_hinglish_card", "bank_sms", f"{bank} card {acc} se {merch} par Rs {amt_str} kharch hue {date}", merch, acc, False),
            ("train_notif_hinglish_gpay", "upi_push", f"Google Pay se {merch} ko ₹{amt_str} bheje gaye ({acc})", merch, acc, False),
            ("train_notif_hinglish_upi", "upi_push", f"PhonePe par {merch} ko ₹{amt_str} payment successful hua", merch, None, False),
            ("train_notif_exp_hi_kat_gaye", "bank_sms", f"{bank} {acc} se {merch} ke liye ₹{amt_str} kat gaye {date}", merch, acc, False),
            ("train_notif_exp_hi_bal_first", "bank_sms", f"Bal Rs {decoy_bal} bacha hai, {merch} par ₹{amt_str} pay karne ke baad ({acc})", merch, acc, True),
            ("train_notif_exp_hi_kharch", "upi_push", f"Paytm se {merch} par Rs {amt_str} kharch kiye ({date})", merch, None, False),
            ("train_notif_exp_hi_mangwaya", "commerce_push", f"{merch} se ₹{amt_str} ka order confirm hua, payment done", merch, None, False),
            ("train_notif_exp_hi_diye", "upi_push", f"Aapne {merch} ko ₹{amt_str} diye {bank} {acc} se", merch, acc, False),
            ("train_notif_exp_hi_liya", "commerce_push", f"{merch} se Rs {amt_str} ka saman liya, UPI paid from {acc}", merch, acc, False),
            ("train_notif_exp_hi_short", "bank_sms", f"{bank} {acc} se {amt_str} kata {merch} par", merch, acc, True),
            ("train_notif_exp_hi_upi_done", "upi_push", f"UPI txn {amt_str} paid to {merch} ({acc})", merch, acc, True),
        ]
        fam, ch, text, m_ent, a_ent, is_adv = rng.choice(specs)
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hinglish", channel=ch,
            text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=a_ent, template_family=fam, is_adversarial=is_adv,
        )

    if label == "INCOME":
        if language == "en":
            app = rng.choice(["Google Pay", "PhonePe", "Paytm"])
            specs = [
                ("train_notif_income_bank", "bank_sms", f"{bank} A/c {acc} credited with INR {amt_str} on {date} from {person} Ref {ref}", person, acc, False),
                ("train_notif_income_upi", "upi_push", f"Received ₹{amt_str} from {person} via {app} into {acc}", person, acc, False),
                ("train_notif_income_refund", "bank_sms", f"Refund of Rs.{amt_str} from {merch} credited to {bank} A/c {acc}", merch, acc, False),
                ("train_notif_inc_en_salary", "bank_sms", f"Salary of Rs {amt_str} credited to {bank} {acc} on {date}. Avl Bal Rs {decoy_bal}", bank, acc, False),
                ("train_notif_inc_en_bal_after", "bank_sms", f"Bal is Rs {decoy_bal} after {person} transferred Rs {amt_str} to {bank} {acc}", person, acc, True),
                ("train_notif_inc_en_cashback_real", "upi_push", f"Cashback of ₹{amt_str} from {merch} deposited into {bank} {acc}", merch, acc, False),
                ("train_notif_inc_en_deposited", "bank_sms", f"INR {amt_str} deposited in {bank} A/c {acc} by {person} on {date}", person, acc, False),
            ]
            fam, ch, text, m_ent, a_ent, is_adv = rng.choice(specs)
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="en", channel=ch,
                text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
                merchant=m_ent, account=a_ent, template_family=fam, is_adversarial=is_adv,
            )

        specs = [
            ("train_notif_income_hinglish", "bank_sms", f"Aapke {bank} A/c {acc} me {person} se ₹{amt_str} jama hue Ref {ref}", person, acc, False),
            ("train_notif_income_hinglish_upi", "upi_push", f"{person} ne PhonePe se ₹{amt_str} bheje aapke {acc} me", person, acc, False),
            ("train_notif_inc_hi_aaye", "bank_sms", f"{bank} {acc} me {person} se Rs {amt_str} aaye hain {date}", person, acc, False),
            ("train_notif_inc_hi_mila", "upi_push", f"Aapko {person} se ₹{amt_str} mila Google Pay par ({acc})", person, acc, False),
            ("train_notif_inc_hi_salary", "bank_sms", f"Salary ke ₹{amt_str} aapke {bank} {acc} me credit ho gaye", bank, acc, False),
            ("train_notif_inc_hi_refund", "bank_sms", f"{merch} se ₹{amt_str} ka refund aapke {bank} {acc} me wapas aaya", merch, acc, False),
        ]
        fam, ch, text, m_ent, a_ent, is_adv = rng.choice(specs)
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hinglish", channel=ch,
            text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=a_ent, template_family=fam, is_adversarial=is_adv,
        )

    if label == "BILL_OR_ORDER_ALERT":
        if language == "en":
            telco = rng.choice(["Airtel", "Vi", "BSNL", "Tata Play"])
            sub = rng.choice(["Netflix", "YouTube Premium", "Apple Services"])
            p_amt = float(rng.choice([199, 249, 399, 499]))
            p_str = str(int(p_amt))
            s_amt = float(rng.choice([149, 199, 649]))
            s_str = str(int(s_amt))
            specs = [
                ("train_notif_bill_expiry", "bill_alert", f"Airtel Alert: Your plan expires in {rng.randint(1, 3)} days. Recharge with Rs. {p_str} to continue.", "Airtel", None, p_amt, p_str),
                ("train_notif_bill_autopay", "bill_alert", f"Autopay of Rs. {s_str} for {sub} on {bank} A/c {acc} failed due to insufficient balance.", sub, acc, s_amt, s_str),
                ("train_notif_bill_recharge", "bill_alert", f"{telco} recharge {p_str} due {date}", telco, None, p_amt, p_str),
                ("train_notif_bill_cod", "commerce_push", f"Your {merch} order of ₹{amt_str} is out for delivery (Pay on delivery).", merch, None, amt_val, amt_str),
                ("train_notif_bill_cc", "bill_alert", f"{bank} Credit Card {acc} bill of ₹{amt_str} is generated and due on {date}.", bank, acc, amt_val, amt_str),
                ("train_notif_bill_en_upcoming_si", "bill_alert", f"Upcoming mandate: {merch} auto-debit of Rs {amt_str} scheduled for {date} on {acc}", merch, acc, amt_val, amt_str),
                ("train_notif_bill_en_declined", "bill_alert", f"Payment of Rs {amt_str} to {merch} declined on {bank} {acc} - retry now", merch, acc, amt_val, amt_str),
                ("train_notif_bill_en_min_due", "bill_alert", f"{bank} {acc} statement ready: Min due Rs {decoy_cb}.00, Total due Rs {amt_str}", bank, acc, amt_val, amt_str),
            ]
            fam, ch, text, m_ent, a_ent, b_val, b_str = rng.choice(specs)
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="en", channel=ch,
                text=text, label="BILL_OR_ORDER_ALERT", amount_val=b_val, amount_str=b_str,
                merchant=m_ent, account=a_ent, template_family=fam,
            )

        specs = [
            ("train_notif_bill_hinglish", "bill_alert", f"Aapka {merch} bill ₹{amt_str} {date} tak due hai, jaldi pay karein", merch, None),
            ("train_notif_bill_hinglish_cod", "commerce_push", f"Aapka {merch} order ₹{amt_str} ka delivery ke liye nikla hai (Pay on delivery)", merch, None),
            ("train_notif_bill_hi_autopay_fail", "bill_alert", f"{merch} ka ₹{amt_str} wala auto-pay {bank} {acc} par fail ho gaya", merch, acc),
            ("train_notif_bill_hi_recharge_due", "bill_alert", f"Aapka {merch} plan khatam hone wala hai, Rs {amt_str} se recharge karein", merch, None),
            ("train_notif_bill_hi_cc_stmt", "bill_alert", f"{bank} card {acc} ka bill ₹{amt_str} generate hua hai, due date {date}", bank, acc),
            ("train_notif_bill_hi_mandate", "bill_alert", f"Kal {merch} ke ₹{amt_str} ka standing instruction {acc} se katega", merch, acc),
        ]
        fam, ch, text, m_ent, a_ent = rng.choice(specs)
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hinglish", channel=ch,
            text=text, label="BILL_OR_ORDER_ALERT", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=a_ent, template_family=fam,
        )

    # SPAM_PROMO_OTP
    otp = _random_otp(rng)
    if language == "en":
        price = rng.choice([49, 69, 99, 129, 149])
        app = rng.choice(["Zepto", "Blinkit", "Swiggy", "Zomato"])
        limit = rng.choice(["75,000", "1,20,000", "2,50,000"])
        specs = [
            ("train_notif_spam_catalog", f"Flat 40% OFF on {app}! Buy Cold Coffee (250 ml) @ ₹{price} today #{rng.randint(10,99)}."),
            ("train_notif_spam_credit", f"Congratulations! Pre-approved personal loan limit of Rs {limit} at 0% EMI. Ref #{rng.randint(100,999)}!"),
            ("train_notif_spam_otp", f"Your OTP for Rs. {amt_str} transaction at {merch} is {otp}. Do not share with anyone."),
            ("train_notif_spam_phish", f"URGENT: Your {bank} KYC is suspended! Claim Rs {amt_str} reward via bit.ly/kyc-{rng.randint(10,99)}"),
            ("train_notif_spam_en_cart_wait", f"Items worth Rs {amt_str} left in your {merch} cart - checkout now for free delivery!"),
            ("train_notif_spam_en_promo_wallet", f"Rs {amt_str} bonus added to your {merch} promotional wallet - expires tonight #{rng.randint(10,99)}"),
            ("train_notif_spam_en_fake_due", f"Avoid late charges on Rs {amt_str} - tap {merch} VIP rewards link to unlock offer"),
            ("train_notif_spam_en_scratch", f"You won a scratch card worth up to Rs {amt_str} on {app}! Claim before 11 PM"),
            ("train_notif_spam_en_kyc_urgent", f"One-time password {otp} for {bank} login verification. Never share OTP."),
        ]
        fam, text = rng.choice(specs)
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="en", channel="promo_spam",
            text=text, label="SPAM_PROMO_OTP", amount_val=None, amount_str=None,
            merchant=None, account=None, template_family=fam, is_adversarial=True,
        )

    limit = rng.choice(["50,000", "80,000", "1,50,000"])
    specs = [
        ("train_notif_spam_hinglish", f"Aapka OTP ₹{amt_str} ke transaction ke liye {otp} hai, kisi se share na karein"),
        ("train_notif_spam_hinglish_offer", f"Dhamaka offer! {merch} par ₹{amt_str} tak ka discount paayein sirf aaj #{rng.randint(10,99)}"),
        ("train_notif_spam_hi_wallet_bonus", f"Aapke {merch} promo wallet me ₹{amt_str} bonus aaya hai, abhi shop karein!"),
        ("train_notif_spam_hi_loan_pre", f"Badhai ho! ₹{limit} ka pre-approved loan aapke {bank} app me ready hai, turant lein"),
        ("train_notif_spam_hi_cart_bait", f"{merch} cart me ₹{amt_str} ka order wait kar raha hai, jaldi checkout karein"),
        ("train_notif_spam_hi_cashback_jeeto", f"Aaj hi {merch} se order karke ₹{amt_str} tak cashback jeeto #{rng.randint(10,99)}"),
        ("train_notif_spam_hi_fake_fee", f"KYC update zaroori hai! {bank} reward ₹{amt_str} claim karne ke liye link kholein"),
    ]
    fam, text = rng.choice(specs)
    return _build_sample(
        sample_id=sample_id, task_type="notification", language="hinglish", channel="promo_spam",
        text=text, label="SPAM_PROMO_OTP", amount_val=None, amount_str=None,
        merchant=None, account=None, template_family=fam, is_adversarial=True,
    )


def _generate_train_voice(
    rng: random.Random, sample_id: str, label: str, language: str
) -> EdgeTrainingSample:
    merch = rng.choice(_ALL_TRAIN_MERCHANTS)
    person = rng.choice(_TRAIN_PERSONS)
    amt_val = _random_amount(rng, 20, 6000)
    amt_str = _format_amount(amt_val, rng.choice(["int", "comma"]))

    if label == "EXPENSE":
        if language == "en":
            specs = [
                ("train_voice_exp_en_spent", f"Spent ₹{amt_str} at {merch}", merch),
                ("train_voice_exp_en_paid", f"Paid Rs. {amt_str} for {merch}", merch),
                ("train_voice_exp_en_ordered", f"Ordered food from {merch} for {amt_str}", merch),
                ("train_voice_exp_en_bought", f"Bought groceries at {merch} worth {amt_str}", merch),
                ("train_voice_exp_en_charged", f"Got charged {amt_str} at {merch} today", merch),
                ("train_voice_exp_en_coffee", f"Had coffee at {merch} for {amt_str} rupees", merch),
                ("train_voice_exp_en_cab", f"Booked a cab on {merch} for {amt_str}", merch),
            ]
        else:
            specs = [
                ("train_voice_exp_hi_kharch", f"Maine {merch} par {amt_str} kharch kiye", merch),
                ("train_voice_exp_hi_diya_upi", f"Aaj {merch} ko {amt_str} diya UPI se", merch),
                ("train_voice_exp_hi_mangwaya", f"{merch} se {amt_str} ka saman mangwaya", merch),
                ("train_voice_exp_hi_liya", f"{merch} se {amt_str} me lunch liya", merch),
                ("train_voice_exp_hi_kat_gaye", f"Mere account se {merch} par {amt_str} kat gaye", merch),
                ("train_voice_exp_hi_diye_pe", f"Chai aur snacks pe {amt_str} diye {merch} par", merch),
                ("train_voice_exp_hi_bill_bhara", f"{merch} ka {amt_str} bill bhar diya", merch),
            ]
        fam, text, m_ent = rng.choice(specs)
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=None, template_family=fam,
        )

    if label == "INCOME":
        if language == "en":
            specs = [
                ("train_voice_inc_en_received", f"Received ₹{amt_str} from {person}", person),
                ("train_voice_inc_en_salary", f"Got salary of ₹{amt_str} from {person}", person),
                ("train_voice_inc_en_freelance", f"Freelance project with {person} paid me {amt_str}", person),
                ("train_voice_inc_en_stipend", f"Stipend of {amt_str} credited from {person}", person),
                ("train_voice_inc_en_cashback", f"Got {amt_str} cashback from {merch}", merch),
                ("train_voice_inc_en_client_sent", f"{person} sent me {amt_str} for design work", person),
            ]
        else:
            specs = [
                ("train_voice_inc_hi_bheje", f"{person} ne mujhe {amt_str} bheje", person),
                ("train_voice_inc_hi_mila", f"Salary bonus {amt_str} mila {person} se", person),
                ("train_voice_inc_hi_salary_aayi", f"Aaj meri salary {amt_str} aayi {person} se", person),
                ("train_voice_inc_hi_freelance_aaya", f"Freelance ka {amt_str} aaya {person} se", person),
                ("train_voice_inc_hi_family_aaye", f"Ghar se {person} ne {amt_str} bheje hain", person),
                ("train_voice_inc_hi_cashback_mila", f"{merch} se {amt_str} cashback mila", merch),
            ]
        fam, text, m_ent = rng.choice(specs)
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=None, template_family=fam,
        )

    if label == "LENT":
        if language == "en":
            specs = [
                ("train_voice_lent_en_to", f"Lent ₹{amt_str} to {person}"),
                ("train_voice_lent_en_loan", f"Gave a loan of {amt_str} to {person}"),
                ("train_voice_lent_en_friend", f"Paid {amt_str} for {person} who will pay back"),
                ("train_voice_lent_en_fronted", f"Fronted {amt_str} cash to {person}"),
                ("train_voice_lent_en_spotted", f"Spotted {person} {amt_str} for lunch"),
                ("train_voice_lent_en_behalf", f"Paid {amt_str} on behalf of {person}"),
                ("train_voice_lent_en_owes_me", f"{person} owes me {amt_str} from yesterday"),
                ("train_voice_lent_en_covered", f"Covered {person} for {amt_str} until Friday"),
                ("train_voice_lent_en_udhar", f"Gave {person} {amt_str} udhar till payday"),
                ("train_voice_lent_en_collect", f"Fronted {amt_str} for {person}, will collect later"),
                ("train_voice_lent_en_advance", f"Advanced {amt_str} cash to {person}"),
            ]
        else:
            specs = [
                ("train_voice_lent_hi_udhar_diye", f"Maine {person} ko {amt_str} udhar diye"),
                ("train_voice_lent_hi_baad_me", f"{person} ko {amt_str} diya baad me dega"),
                ("train_voice_lent_hi_lend_kiya", f"{person} ko {amt_str} lend kiya hai"),
                ("train_voice_lent_hi_udhar_bheja", f"Dost {person} ko {amt_str} udhar bheja"),
                ("train_voice_lent_hi_wapas_dega", f"{person} ko {amt_str} diye hain baad me wapas dega"),
            ]
        fam, text = rng.choice(specs)
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="LENT", amount_val=amt_val, amount_str=amt_str,
            merchant=person, account=None, template_family=fam,
        )

    if label == "BORROWED":
        if language == "en":
            specs = [
                ("train_voice_borr_en_from", f"Borrowed ₹{amt_str} from {person}"),
                ("train_voice_borr_en_took", f"Took {amt_str} loan from {person}"),
                ("train_voice_borr_en_owe", f"Owe {person} {amt_str} for yesterday"),
                ("train_voice_borr_en_advance", f"Got {amt_str} advance from {person} to repay later"),
                ("train_voice_borr_en_repay", f"Got {amt_str} cash from {person} to repay next week"),
                ("train_voice_borr_en_cab", f"Borrowed {amt_str} from {person} for auto fare"),
                ("train_voice_borr_en_short", f"Took {amt_str} from {person} as short loan"),
                ("train_voice_borr_en_owe_back", f"I owe {person} {amt_str} back"),
                ("train_voice_borr_en_picked", f"Picked up {amt_str} from {person}, need to return"),
                ("train_voice_borr_en_credit", f"Took {amt_str} credit from {person} today"),
                ("train_voice_borr_en_udhar", f"Took {amt_str} udhar from {person} for groceries"),
            ]
        else:
            specs = [
                ("train_voice_borr_hi_udhar_liye", f"Maine {person} se {amt_str} udhar liye"),
                ("train_voice_borr_hi_kal_dunga", f"{person} se {amt_str} liye hain kal dunga"),
                ("train_voice_borr_hi_borrow", f"{person} se {amt_str} borrow kiya aaj"),
                ("train_voice_borr_hi_mangwaya", f"Emergency me {person} se {amt_str} udhar mangwaya"),
                ("train_voice_borr_hi_udhar_liya", f"{person} se {amt_str} udhar liya kal wapas dunga"),
            ]
        fam, text = rng.choice(specs)
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="BORROWED", amount_val=amt_val, amount_str=amt_str,
            merchant=person, account=None, template_family=fam,
        )

    if label == "SPLIT_RETURN":
        if language == "en":
            specs = [
                ("train_voice_split_en_returned", f"{person} returned ₹{amt_str} for dinner split"),
                ("train_voice_split_en_share", f"{person} paid back {amt_str} share for cab"),
                ("train_voice_split_en_settled", f"Split settled: {person} gave {amt_str}"),
                ("train_voice_split_en_refunded", f"{person} refunded {amt_str} for movie tickets"),
                ("train_voice_split_en_half", f"{person} refunded my half of {amt_str}"),
                ("train_voice_split_en_ret_money", f"{person} returned split money of {amt_str}"),
                ("train_voice_split_en_tab", f"{person} cleared {amt_str} for our dinner tab"),
                ("train_voice_split_en_reimbursed", f"{person} reimbursed {amt_str} for group cab"),
                ("train_voice_split_en_pizza", f"{person} sent {amt_str} for their pizza share"),
                ("train_voice_split_en_trip", f"Got {amt_str} back from {person} for trip split"),
            ]
        else:
            specs = [
                ("train_voice_split_hi_wapas", f"{person} ne {amt_str} split ke wapas kiye"),
                ("train_voice_split_hi_return", f"{person} ne {amt_str} return kiye dinner ke"),
                ("train_voice_split_hi_hisab", f"{person} ne {amt_str} dekar hisab clear kiya"),
                ("train_voice_split_hi_share", f"Trip split ke {amt_str} {person} ne bheje"),
            ]
        fam, text = rng.choice(specs)
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="SPLIT_RETURN", amount_val=amt_val, amount_str=amt_str,
            merchant=person, account=None, template_family=fam,
        )

    # SAVINGS
    if language == "en":
        specs = [
            ("train_voice_sav_en_sip", f"Put ₹{amt_str} into SIP savings", "SIP"),
            ("train_voice_sav_en_rd", f"Deposited {amt_str} in RD account", "RD"),
            ("train_voice_sav_en_fd", f"Locked {amt_str} into fixed deposit FD", "FD"),
            ("train_voice_sav_en_piggy", f"Saved {amt_str} in my savings goal", "savings"),
            ("train_voice_sav_en_emerg", f"Moved {amt_str} to my emergency fund", "emergency fund"),
            ("train_voice_sav_en_aside", f"Put aside {amt_str} in my savings pot", "savings pot"),
            ("train_voice_sav_en_parked", f"Parked {amt_str} into savings account", "savings account"),
            ("train_voice_sav_en_stashed", f"Stashed {amt_str} for my Goa trip fund", "trip fund"),
            ("train_voice_sav_en_ppf", f"Invested {amt_str} in PPF savings", "PPF"),
            ("train_voice_sav_en_mf", f"Added {amt_str} to mutual fund SIP", "mutual fund"),
            ("train_voice_sav_en_gold", f"Set aside {amt_str} for digital gold savings", "digital gold"),
        ]
    else:
        specs = [
            ("train_voice_sav_hi_sip", f"Maine {amt_str} SIP me daale", "SIP"),
            ("train_voice_sav_hi_fd", f"FD me {amt_str} jama kiye bachat ke liye", "FD"),
            ("train_voice_sav_hi_bachat", f"Aaj {amt_str} bachat me side rakhe", "bachat"),
            ("train_voice_sav_hi_rd", f"RD me {amt_str} bheje monthly savings ke", "RD"),
            ("train_voice_sav_hi_emerg", f"Emergency fund me {amt_str} daal diye", "Emergency fund"),
            ("train_voice_sav_hi_ppf", f"PPF savings me {amt_str} jama kiye", "PPF"),
        ]
    fam, text, m_ent = rng.choice(specs)
    return _build_sample(
        sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
        text=text, label="SAVINGS", amount_val=amt_val, amount_str=amt_str,
        merchant=m_ent, account=None, template_family=fam,
    )


# ---------------------------------------------------------------------------
# OOD EVAL GENERATORS (eval_ood_* template families ONLY - 100% disjoint)
# ---------------------------------------------------------------------------

def _generate_eval_ood_notification(
    rng: random.Random, sample_id: str, label: str, language: str
) -> EdgeTrainingSample:
    bank = rng.choice(_EVAL_BANKS)
    acc = rng.choice(_EVAL_ACCOUNTS)
    merch = rng.choice(_EVAL_MERCHANTS)
    person = rng.choice(_EVAL_PERSONS)
    date = rng.choice(_DATES)
    ref = _random_ref(rng)
    amt_val = _random_amount(rng, 25, 4500)
    amt_str = _format_amount(amt_val, rng.choice(["int", "comma", "dec2"]))

    # Ensure decoy numbers in multi-number traps never equal amt_val
    decoy_bal = f"{rng.randint(12000, 48000):,}.00"
    decoy_cb = str(rng.choice([100, 150, 200, 250]))
    if float(decoy_cb) == amt_val:
        decoy_cb = "275"

    if label == "EXPENSE":
        if language == "en":
            variant = rng.choice(["fintech_unseen", "typo_short", "multinum_bal_first", "multinum_cb_first"])
            if variant == "fintech_unseen":
                text = rng.choice([
                    f"{bank} alert: INR {amt_str} gone towards {merch} on {date} ({acc})",
                    f"spent {amt_str} via UPI @ {merch} using {bank} {acc}",
                ])
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="en", channel="upi_push",
                    text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                    merchant=merch, account=acc, template_family="eval_ood_notif_fintech_unseen",
                    is_adversarial=True, trap_type="unseen_fintech_phrasing",
                )
            if variant == "typo_short":
                text = f"{bank} {acc}: debtd {amt_str} to {merch} ref {ref}"
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="en", channel="bank_sms",
                    text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                    merchant=merch, account=acc, template_family="eval_ood_notif_typo_short",
                    is_adversarial=True, trap_type="abbreviated_typo_debit",
                )
            if variant == "multinum_bal_first":
                text = f"Avl Bal Rs {decoy_bal} after Rs {amt_str} spent at {merch} via {bank} {acc}"
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="en", channel="bank_sms",
                    text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                    merchant=merch, account=acc, template_family="eval_ood_notif_multinum_bal",
                    is_adversarial=True, trap_type="multi_number_bal_first",
                )
            text = f"Get up to Rs {decoy_cb} cashback on your next order! Paid Rs {amt_str} to {merch} via {bank}"
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="en", channel="commerce_push",
                text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                merchant=merch, account=None, template_family="eval_ood_notif_multinum_cb",
                is_adversarial=True, trap_type="multi_number_cashback_first",
            )

        variant = rng.choice(["kat_gaye", "bal_first", "fintech_alert"])
        if variant == "kat_gaye":
            text = f"{bank} {acc} se {amt_str} rupaye {merch} ke liye kat gaye ({date})"
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="hinglish", channel="bank_sms",
                text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                merchant=merch, account=acc, template_family="eval_ood_notif_hinglish_exp",
                is_adversarial=True, trap_type="hinglish_ood_debit",
            )
        if variant == "bal_first":
            text = f"Bal ₹{decoy_bal} bacha hai, {merch} pe ₹{amt_str} kharch karne ke baad"
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="hinglish", channel="bank_sms",
                text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                merchant=merch, account=None, template_family="eval_ood_notif_hinglish_multinum",
                is_adversarial=True, trap_type="multi_number_bal_first",
            )
        text = f"{bank} alert: {merch} ko ₹{amt_str} gaya {acc} se"
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hinglish", channel="upi_push",
            text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
            merchant=merch, account=acc, template_family="eval_ood_notif_hinglish_fintech",
            is_adversarial=True, trap_type="unseen_fintech_phrasing",
        )

    if label == "INCOME":
        if language == "en":
            text = rng.choice([
                f"{bank} {acc} got +Rs.{amt_str} incoming from {person} ({date})",
                f"Bal now Rs {decoy_bal} after {person} sent Rs {amt_str} to {bank} {acc}",
            ])
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="en", channel="upi_push",
                text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
                merchant=person, account=acc, template_family="eval_ood_notif_income_en",
                is_adversarial=True,
            )
        if rng.random() < 0.5:
            text = f"{person} ne {bank} {acc} me ₹{amt_str} daal diye ({date})"
            fam = "eval_ood_notif_income_hinglish"
        else:
            text = f"Bal ab ₹{decoy_bal} hai, {person} ne ₹{amt_str} bheje {bank} {acc} me"
            fam = "eval_ood_notif_income_hinglish_bal"
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hinglish", channel="upi_push",
            text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
            merchant=person, account=acc, template_family=fam,
            is_adversarial=True,
        )

    if label == "BILL_OR_ORDER_ALERT":
        if language == "en":
            text = rng.choice([
                f"Min Due Rs {decoy_cb}.00 | Statement total Rs {amt_str} for {bank} {acc} on {date}",
                f"Reminder: {merch} subscription renewal of Rs {amt_str} scheduled tomorrow on {bank}",
                f"Standing instruction for {merch} ₹{amt_str} could not go through on {acc}",
            ])
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="en", channel="bill_alert",
                text=text, label="BILL_OR_ORDER_ALERT", amount_val=amt_val, amount_str=amt_str,
                merchant=merch if merch in text else bank, account=acc if acc in text else None,
                template_family="eval_ood_notif_bill_en", is_adversarial=True,
                trap_type="ood_bill_or_failed_si",
            )
        if rng.random() < 0.55:
            text = f"{merch} ka ₹{amt_str} wala auto-debit balance kam hone se ruk gaya"
            fam = "eval_ood_notif_bill_hinglish"
        else:
            text = f"Reminder: {bank} {acc} ka bill ₹{amt_str} kal due hai"
            fam = "eval_ood_notif_bill_hinglish_due"
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hinglish", channel="bill_alert",
            text=text, label="BILL_OR_ORDER_ALERT", amount_val=amt_val, amount_str=amt_str,
            merchant=merch if merch in text else bank, account=acc if acc in text else None,
            template_family=fam, is_adversarial=True,
        )

    # SPAM_PROMO_OTP: disguised bank/order/wallet traps with 100% 'O' BIO tags
    if language == "en":
        variant = rng.choice(["wallet_credit", "cart_bait", "loan_transfer", "fake_late_fee"])
        if variant == "wallet_credit":
            text = f"Rs {amt_str} credited to your {merch} promo wallet - shop before midnight #{rng.randint(10,99)}"
        elif variant == "cart_bait":
            text = f"Your order of Rs {amt_str} is waiting in your {merch} cart, pay now for express delivery"
        elif variant == "loan_transfer":
            limit = rng.choice(["50,000", "60,000", "1,50,000"])
            text = f"Pre-approved Rs {limit} transferred to your {bank} loan limit - activate in 1 tap"
        else:
            text = f"Bill of Rs {amt_str} due tomorrow - pay now via {merch} rewards link to avoid late fee"
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="en", channel="promo_spam",
            text=text, label="SPAM_PROMO_OTP", amount_val=None, amount_str=None,
            merchant=None, account=None, template_family=f"eval_ood_notif_spam_{variant}",
            is_adversarial=True, trap_type=f"disguised_{variant}",
        )
    if rng.random() < 0.65:
        text = rng.choice([
            f"₹{amt_str} cashback jeetein aaj hi {merch} recharge karke #{rng.randint(10,99)}",
            f"Aapke {merch} wallet me Rs {amt_str} bonus credit hua hai, abhi use karein!",
        ])
        fam = "eval_ood_notif_spam_hinglish"
    else:
        limit = rng.choice(["50,000", "75,000", "1,25,000"])
        text = f"Pre-approved ₹{limit} loan aapke {bank} account me ready hai - 1 tap me activate karein"
        fam = "eval_ood_notif_spam_hinglish_loan"
    return _build_sample(
        sample_id=sample_id, task_type="notification", language="hinglish", channel="promo_spam",
        text=text, label="SPAM_PROMO_OTP", amount_val=None, amount_str=None,
        merchant=None, account=None, template_family=fam,
        is_adversarial=True, trap_type="disguised_hinglish_promo",
    )


def _generate_eval_ood_voice(
    rng: random.Random, sample_id: str, label: str, language: str
) -> EdgeTrainingSample:
    merch = rng.choice(_EVAL_MERCHANTS)
    person = rng.choice(_EVAL_PERSONS)
    amt_val = _random_amount(rng, 30, 5000)
    amt_str = _format_amount(amt_val, rng.choice(["int", "comma"]))

    if label == "EXPENSE":
        if language == "en":
            text = rng.choice([
                f"blew {amt_str} bucks at {merch} last night",
                f"grabbed dinner from {merch} worth {amt_str}",
            ])
            return _build_sample(
                sample_id=sample_id, task_type="voice", language="en", channel="voice_clause",
                text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                merchant=merch, account=None, template_family="eval_ood_voice_expense_en",
                is_adversarial=True,
            )
        if rng.random() < 0.55:
            text = f"kal raat {merch} pe {amt_str} uda diye"
            fam = "eval_ood_voice_expense_hinglish"
        else:
            text = f"{merch} se {amt_str} ka dinner mangwaya"
            fam = "eval_ood_voice_expense_hinglish_slang"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language="hinglish", channel="voice_clause",
            text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
            merchant=merch, account=None, template_family=fam,
            is_adversarial=True,
        )

    if label == "INCOME":
        if language == "en":
            text = f"client {person} cleared {amt_str} for my freelance gig"
            return _build_sample(
                sample_id=sample_id, task_type="voice", language="en", channel="voice_clause",
                text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
                merchant=person, account=None, template_family="eval_ood_voice_income_en",
                is_adversarial=True,
            )
        text = f"{person} bhai se freelance ke {amt_str} aaye aaj"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language="hinglish", channel="voice_clause",
            text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
            merchant=person, account=None, template_family="eval_ood_voice_income_hinglish",
            is_adversarial=True,
        )

    if label == "LENT":
        if language == "en":
            text, m_ent, fam = f"spotted {person} {amt_str} until payday", person, "eval_ood_voice_lent_en"
        else:
            text = rng.choice([
                f"{person} ko kal {amt_str} dekar aaya wapas dega",
                f"{person} ne usko {amt_str} diya",
            ])
            m_ent, fam = person, "eval_ood_voice_lent_hinglish"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="LENT", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=None, template_family=fam, is_adversarial=True,
        )

    if label == "BORROWED":
        if language == "en":
            text, m_ent, fam = f"took {amt_str} from {person} to cover cab fare", person, "eval_ood_voice_borrowed_en"
        else:
            text, m_ent, fam = f"{person} se kal {amt_str} udhar pakda", person, "eval_ood_voice_borrowed_hinglish"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="BORROWED", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=None, template_family=fam, is_adversarial=True,
        )

    if label == "SPLIT_RETURN":
        if language == "en":
            text, m_ent, fam = f"{person} settled {amt_str} for our coffee tab", person, "eval_ood_voice_split_en"
        else:
            text = rng.choice([
                f"{person} bhai ne {amt_str} bheje chai ke",
                f"{person} ne {amt_str} return kiye instamart ke",
            ])
            m_ent, fam = person, "eval_ood_voice_split_hinglish"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="SPLIT_RETURN", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=None, template_family=fam, is_adversarial=True,
        )

    # SAVINGS
    if language == "en":
        text, m_ent, fam = f"stashed {amt_str} away in emergency fund", "emergency fund", "eval_ood_voice_savings_en"
    else:
        text, m_ent, fam = f"emergency fund me {amt_str} side rakhe", "emergency fund", "eval_ood_voice_savings_hinglish"
    return _build_sample(
        sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
        text=text, label="SAVINGS", amount_val=amt_val, amount_str=amt_str,
        merchant=m_ent, account=None, template_family=fam, is_adversarial=True,
    )


def _sample_language(rng: random.Random) -> str:
    return "en" if rng.random() < 0.55 else "hinglish"


def _sample_notif_label(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.36:
        return "EXPENSE"
    if r < 0.56:
        return "INCOME"
    if r < 0.78:
        return "BILL_OR_ORDER_ALERT"
    return "SPAM_PROMO_OTP"


def _sample_voice_label(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.25:
        return "EXPENSE"
    if r < 0.45:
        return "INCOME"
    if r < 0.60:
        return "LENT"
    if r < 0.74:
        return "BORROWED"
    if r < 0.87:
        return "SPLIT_RETURN"
    return "SAVINGS"


def _generate_split(
    count: int,
    seed: int,
    prefix: str,
    is_eval: bool,
    forbidden_norm_texts: set[str],
) -> tuple[list[EdgeTrainingSample], set[str]]:
    rng = random.Random(seed)
    samples: list[EdgeTrainingSample] = []
    seen_norm: set[str] = set()

    if is_eval:
        anchors = [
            _build_sample(
                sample_id=f"{prefix}_00001",
                task_type="notification",
                language="en",
                channel="bank_sms",
                text="Avl Bal Rs 14,520.00 after Rs 89.00 spent at Zepto Marketplace on Jupiter X3266",
                label="EXPENSE",
                amount_val=89.0,
                amount_str="89.00",
                merchant="Zepto Marketplace",
                account="X3266",
                template_family="eval_ood_notif_multinum_bal",
                is_adversarial=True,
                trap_type="multi_number_bal_first",
            ),
            _build_sample(
                sample_id=f"{prefix}_00002",
                task_type="notification",
                language="en",
                channel="commerce_push",
                text="Get up to Rs 200 cashback on your next order! Paid Rs 349 to Blinkit Express",
                label="EXPENSE",
                amount_val=349.0,
                amount_str="349",
                merchant="Blinkit Express",
                account=None,
                template_family="eval_ood_notif_multinum_cb",
                is_adversarial=True,
                trap_type="multi_number_cashback_first",
            ),
            _build_sample(
                sample_id=f"{prefix}_00003",
                task_type="notification",
                language="en",
                channel="promo_spam",
                text="Rs 500 credited to your Myntra promo wallet - shop before midnight",
                label="SPAM_PROMO_OTP",
                amount_val=None,
                amount_str=None,
                merchant=None,
                account=None,
                template_family="eval_ood_notif_spam_wallet_credit",
                is_adversarial=True,
                trap_type="disguised_wallet_credit",
            ),
            _build_sample(
                sample_id=f"{prefix}_00004",
                task_type="notification",
                language="en",
                channel="bill_alert",
                text="Jio recharge 299",
                label="BILL_OR_ORDER_ALERT",
                amount_val=299.0,
                amount_str="299",
                merchant="Jio",
                account=None,
                template_family="eval_ood_dual_head_phrase",
                is_adversarial=True,
                trap_type="dual_head_same_phrase",
            ),
            _build_sample(
                sample_id=f"{prefix}_00005",
                task_type="voice",
                language="en",
                channel="voice_clause",
                text="Jio recharge 299",
                label="EXPENSE",
                amount_val=299.0,
                amount_str="299",
                merchant="Jio",
                account=None,
                template_family="eval_ood_dual_head_phrase",
                is_adversarial=True,
                trap_type="dual_head_same_phrase",
            ),
            _build_sample(
                sample_id=f"{prefix}_00006",
                task_type="voice",
                language="hinglish",
                channel="voice_clause",
                text="zomto se 420 ka dinner mangwaya",
                label="EXPENSE",
                amount_val=420.0,
                amount_str="420",
                merchant="zomto",
                account=None,
                template_family="eval_ood_voice_expense_hinglish",
                is_adversarial=True,
                trap_type="typo_slang_voice",
            ),
            _build_sample(
                sample_id=f"{prefix}_00007",
                task_type="voice",
                language="hinglish",
                channel="voice_clause",
                text="ram ne usko 150 diya",
                label="LENT",
                amount_val=150.0,
                amount_str="150",
                merchant="ram",
                account=None,
                template_family="eval_ood_voice_lent_hinglish",
                is_adversarial=True,
                trap_type="hinglish_slang_lent",
            ),
            _build_sample(
                sample_id=f"{prefix}_00008",
                task_type="voice",
                language="hinglish",
                channel="voice_clause",
                text="kal raat coffee pe 180 uda diye",
                label="EXPENSE",
                amount_val=180.0,
                amount_str="180",
                merchant="coffee",
                account=None,
                template_family="eval_ood_voice_expense_hinglish",
                is_adversarial=True,
                trap_type="hinglish_slang_expense",
            ),
            _build_sample(
                sample_id=f"{prefix}_00009",
                task_type="voice",
                language="hinglish",
                channel="voice_clause",
                text="nishtha ne 50 return kiye instamart ke",
                label="SPLIT_RETURN",
                amount_val=50.0,
                amount_str="50",
                merchant="nishtha",
                account=None,
                template_family="eval_ood_voice_split_hinglish",
                is_adversarial=True,
                trap_type="hinglish_split_return",
            ),
        ]
        for a in anchors:
            samples.append(a)
            seen_norm.add(normalize_text(a.text))

    attempts = 0
    max_attempts = count * 40
    while len(samples) < count and attempts < max_attempts:
        attempts += 1
        idx = len(samples) + 1
        sample_id = f"{prefix}_{idx:05d}"
        is_notif = rng.random() < (0.65 if is_eval else 0.50)
        lang = _sample_language(rng)

        if is_eval:
            if is_notif:
                sample = _generate_eval_ood_notification(
                    rng, sample_id, _sample_notif_label(rng), lang
                )
            else:
                sample = _generate_eval_ood_voice(
                    rng, sample_id, _sample_voice_label(rng), lang
                )
        else:
            if is_notif:
                sample = _generate_train_notification(
                    rng, sample_id, _sample_notif_label(rng), lang
                )
            else:
                sample = _generate_train_voice(
                    rng, sample_id, _sample_voice_label(rng), lang
                )

        norm = normalize_text(sample.text)
        if norm in forbidden_norm_texts or norm in seen_norm:
            continue
        seen_norm.add(norm)
        samples.append(sample)

    if len(samples) != count:
        raise RuntimeError(f"Expected {count} samples, generated {len(samples)}")

    return samples, seen_norm


def _write_jsonl(path: Path, samples: list[EdgeTrainingSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for s in samples:
            f.write(s.model_dump_json() + "\n")


def file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_train_only(output_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Regenerate ONLY ``train.jsonl`` against the frozen ``eval_hard.jsonl``."""
    eval_path = output_dir / "eval_hard.jsonl"
    if not eval_path.exists():
        raise FileNotFoundError(f"Frozen eval file not found at {eval_path}")

    before_sha = file_sha256(eval_path)
    eval_samples = [
        EdgeTrainingSample.model_validate_json(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_norms = {normalize_text(s.text) for s in eval_samples}
    eval_families = {s.template_family for s in eval_samples if s.template_family}

    train_samples, train_norms = _generate_split(
        TRAIN_COUNT, TRAIN_SEED, "train", is_eval=False, forbidden_norm_texts=eval_norms
    )

    overlap = eval_norms & train_norms
    if overlap:
        raise AssertionError(f"Train/Eval text leakage detected: {len(overlap)} rows")

    train_families = {s.template_family for s in train_samples if s.template_family}
    fam_overlap = train_families & eval_families
    if fam_overlap:
        raise AssertionError(f"Train/Eval template_family leakage: {fam_overlap}")

    _write_jsonl(output_dir / "train.jsonl", train_samples)
    after_sha = file_sha256(eval_path)
    assert before_sha == after_sha, "Frozen eval_hard.jsonl SHA-256 changed!"

    return {
        "mode": "train_only",
        "eval_hard_sha256": after_sha,
        "train_count": len(train_samples),
        "eval_count": len(eval_samples),
        "text_overlap_count": len(overlap),
        "template_family_overlap_count": len(fam_overlap),
        "train_template_families": len(train_families),
        "eval_template_families": len(eval_families),
        "train_tasks": dict(Counter(s.task_type for s in train_samples)),
        "train_languages": dict(Counter(s.language for s in train_samples)),
    }


def generate_all(output_dir: Path = DATA_DIR, force_eval: bool = False) -> dict[str, Any]:
    """Generate datasets. Protects existing ``eval_hard.jsonl`` unless ``force_eval=True``."""
    eval_path = output_dir / "eval_hard.jsonl"
    if eval_path.exists() and not force_eval:
        return generate_train_only(output_dir)

    eval_samples, eval_norms = _generate_split(
        EVAL_COUNT, EVAL_SEED, "eval", is_eval=True, forbidden_norm_texts=set()
    )
    train_samples, train_norms = _generate_split(
        TRAIN_COUNT, TRAIN_SEED, "train", is_eval=False, forbidden_norm_texts=eval_norms
    )

    overlap = eval_norms & train_norms
    if overlap:
        raise AssertionError(f"Train/Eval text leakage detected: {len(overlap)} rows")

    train_families = {s.template_family for s in train_samples if s.template_family}
    eval_families = {s.template_family for s in eval_samples if s.template_family}
    fam_overlap = train_families & eval_families
    if fam_overlap:
        raise AssertionError(f"Train/Eval template_family leakage: {fam_overlap}")

    _write_jsonl(eval_path, eval_samples)
    _write_jsonl(output_dir / "train.jsonl", train_samples)
    _write_jsonl(output_dir / "adversarial_contrib_template.jsonl", eval_samples[:10])

    return {
        "mode": "full",
        "eval_hard_sha256": file_sha256(eval_path),
        "train_count": len(train_samples),
        "eval_count": len(eval_samples),
        "text_overlap_count": len(overlap),
        "template_family_overlap_count": len(fam_overlap),
        "train_template_families": len(train_families),
        "eval_template_families": len(eval_families),
        "train_tasks": dict(Counter(s.task_type for s in train_samples)),
        "eval_tasks": dict(Counter(s.task_type for s in eval_samples)),
        "train_languages": dict(Counter(s.language for s in train_samples)),
        "eval_languages": dict(Counter(s.language for s in eval_samples)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate v2-mobile-encoder datasets.")
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Regenerate ONLY train.jsonl against frozen eval_hard.jsonl.",
    )
    parser.add_argument(
        "--force-eval",
        action="store_true",
        help="Allow overwriting eval_hard.jsonl (disabled by default).",
    )
    args = parser.parse_args()
    summary = generate_train_only() if args.train_only else generate_all(force_eval=args.force_eval)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
