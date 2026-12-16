"""Seeded deterministic dataset generator for v2-mobile-encoder.

Enforces strict template-family disjointness between ``train.jsonl`` (25,000 rows)
and ``eval_hard.jsonl`` (1,000 Out-of-Distribution adversarial rows), plus 0 exact/
normalized text overlap and 0 real PII.
"""

from __future__ import annotations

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

_TRAIN_MERCHANTS_HI = [
    "किराना स्टोर",
    "चाय दुकान",
    "सब्जी मंडी",
    "मेडिकल स्टोर",
    "दूध डेयरी",
    "स्विगी",
    "ज़ोमैटो",
    "ज़ेप्टो",
    "ब्लिंकिट",
    "अमेज़न",
    "फ्लिपकार्ट",
    "मेट्रो कार्ड",
    "बिजली बिल",
    "मोबाइल रिचार्ज",
    "एयरटेल",
]

_EVAL_MERCHANTS_HI = [
    "रमेश किराना",
    "कावेरी मेडिकल",
    "नंदिनी डेयरी",
    "हल्दीराम",
    "सागर रत्न",
    "बिगबास्केट",
    "जियो फाइबर",
    "टाटा पावर",
    "सिटी बेकरी",
    "पंकज सहगल",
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

_TRAIN_PERSONS_HI = ["राहुल", "प्रिया", "अमित", "नेहा", "विक्रम", "स्नेहा", "करण", "पूजा"]
_EVAL_PERSONS_HI = ["रोहन", "मीरा", "तरुण", "निशा", "गौरव", "श्रेया"]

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

_TRAIN_BANKS_HI = ["एचडीएफसी", "एक्सिस", "कोटक", "पीएनबी", "बैंक ऑफ बड़ौदा"]
_EVAL_BANKS_HI = ["फेडरल बैंक", "केनरा बैंक", "आईडीएफसी फर्स्ट", "सारस्वत बैंक", "जुपिटर"]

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
    bank_hi = rng.choice(_TRAIN_BANKS_HI)
    acc = rng.choice(_TRAIN_ACCOUNTS)
    merch = rng.choice(_TRAIN_MERCHANTS)
    merch_hi = rng.choice(_TRAIN_MERCHANTS_HI)
    person = rng.choice(_TRAIN_PERSONS)
    person_hi = rng.choice(_TRAIN_PERSONS_HI)
    date = rng.choice(_DATES)
    ref = _random_ref(rng)
    amt_val = _random_amount(rng, 25, 8500)
    amt_str = _format_amount(amt_val, rng.choice(["int", "comma", "dec2"]))

    if label == "EXPENSE":
        if language == "en":
            variant = rng.choice(["sbi_currencyless", "icici_trap", "bank_sms", "upi_push", "commerce_order"])
            if variant == "sbi_currencyless":
                amt_str = f"{amt_val:.2f}"
                text = f"Dear UPI user A/C {acc} debited by {amt_str} on date {date} trf to {merch} Refno {ref}"
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="en", channel="bank_sms",
                    text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                    merchant=merch, account=acc, template_family="train_notif_sbi_currencyless",
                    is_adversarial=True, trap_type="sbi_currencyless_debit",
                )
            if variant == "icici_trap":
                text = f"ICICI Bank Acct {acc} debited for Rs {amt_str} on {date}; {merch} credited. UPI:{ref}"
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="en", channel="bank_sms",
                    text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                    merchant=merch, account=acc, template_family="train_notif_icici_trap",
                    is_adversarial=True, trap_type="icici_own_debit_merch_credit",
                )
            if variant == "bank_sms":
                curr = rng.choice(["Rs.", "INR", "₹"])
                text = f"{curr} {amt_str} spent on {bank} Card {acc} at {merch} on {date}. Avl Bal Rs 24,500.00"
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="en", channel="bank_sms",
                    text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                    merchant=merch, account=acc, template_family="train_notif_bank_sms",
                )
            if variant == "upi_push":
                app = rng.choice(["Google Pay", "PhonePe", "Paytm"])
                curr = rng.choice(["₹", "Rs."])
                text = f"Paid {curr}{amt_str} to {merch} via {app} from {acc}"
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="en", channel="upi_push",
                    text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                    merchant=merch, account=acc, template_family="train_notif_upi_push",
                )
            app_merch = rng.choice(["Zepto", "Blinkit", "Swiggy", "Zomato"])
            text = f"Order confirmed! Paid ₹{amt_str} on {app_merch} for your order #{rng.randint(1000,9999)}"
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="en", channel="commerce_push",
                text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                merchant=app_merch, account=None, template_family="train_notif_commerce_order",
            )

        if language == "hinglish":
            choice = rng.choice(["sms", "upi"])
            if choice == "sms":
                text = f"Aapke {bank} A/c {acc} se Rs.{amt_str} {merch} ko UPI se transfer hue Ref {ref}"
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="hinglish", channel="bank_sms",
                    text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                    merchant=merch, account=acc, template_family="train_notif_hinglish_sms",
                )
            text = f"PhonePe par {merch} ko ₹{amt_str} payment successful hua"
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="hinglish", channel="upi_push",
                text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                merchant=merch, account=None, template_family="train_notif_hinglish_upi",
            )

        choice = rng.choice(["sms", "upi"])
        if choice == "sms":
            text = f"{bank_hi} खाते {acc} से ₹{amt_str} {merch_hi} को यूपीआई द्वारा भेजे गए।"
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="hi_deva", channel="bank_sms",
                text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                merchant=merch_hi, account=acc, template_family="train_notif_hi_bank",
            )
        text = f"गूगल पे से {merch_hi} को ₹{amt_str} का भुगतान सफल रहा।"
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hi_deva", channel="upi_push",
            text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
            merchant=merch_hi, account=None, template_family="train_notif_hi_upi",
        )

    if label == "INCOME":
        if language == "en":
            variant = rng.choice(["bank_cr", "upi_recv", "refund"])
            if variant == "bank_cr":
                text = f"{bank} A/c {acc} credited with INR {amt_str} on {date} from {person} Ref {ref}"
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="en", channel="bank_sms",
                    text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
                    merchant=person, account=acc, template_family="train_notif_income_bank",
                )
            if variant == "upi_recv":
                app = rng.choice(["Google Pay", "PhonePe", "Paytm"])
                text = f"Received ₹{amt_str} from {person} via {app} into {acc}"
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="en", channel="upi_push",
                    text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
                    merchant=person, account=acc, template_family="train_notif_income_upi",
                )
            text = f"Refund of Rs.{amt_str} from {merch} credited to {bank} A/c {acc}"
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="en", channel="bank_sms",
                text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
                merchant=merch, account=acc, template_family="train_notif_income_refund",
            )
        if language == "hinglish":
            text = f"Aapke {bank} A/c {acc} me {person} se ₹{amt_str} jama hue Ref {ref}"
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="hinglish", channel="bank_sms",
                text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
                merchant=person, account=acc, template_family="train_notif_income_hinglish",
            )
        text = f"{bank_hi} खाते {acc} में {person_hi} से ₹{amt_str} जमा हुए।"
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hi_deva", channel="bank_sms",
            text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
            merchant=person_hi, account=acc, template_family="train_notif_income_hi",
        )

    if label == "BILL_OR_ORDER_ALERT":
        if language == "en":
            variant = rng.choice(["expiry", "autopay", "recharge", "cod", "cc_bill"])
            if variant == "expiry":
                p_amt = float(rng.choice([239, 349, 666, 749]))
                p_str = str(int(p_amt))
                text = f"Airtel Alert: Your plan expires in {rng.randint(1, 3)} days. Recharge with Rs. {p_str} to continue."
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="en", channel="bill_alert",
                    text=text, label="BILL_OR_ORDER_ALERT", amount_val=p_amt, amount_str=p_str,
                    merchant="Airtel", account=None, template_family="train_notif_bill_expiry",
                )
            if variant == "autopay":
                sub = rng.choice(["Netflix", "YouTube Premium", "Apple Services"])
                s_amt = float(rng.choice([149, 199, 649]))
                s_str = str(int(s_amt))
                text = f"Autopay of Rs. {s_str} for {sub} on {bank} A/c {acc} failed due to insufficient balance."
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="en", channel="bill_alert",
                    text=text, label="BILL_OR_ORDER_ALERT", amount_val=s_amt, amount_str=s_str,
                    merchant=sub, account=acc, template_family="train_notif_bill_autopay",
                )
            if variant == "recharge":
                telco = rng.choice(["Airtel", "Vi", "BSNL", "Tata Play"])
                p_amt = float(rng.choice([199, 249, 399, 499]))
                p_str = str(int(p_amt))
                text = f"{telco} recharge {p_str} due {date}"
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="en", channel="bill_alert",
                    text=text, label="BILL_OR_ORDER_ALERT", amount_val=p_amt, amount_str=p_str,
                    merchant=telco, account=None, template_family="train_notif_bill_recharge",
                )
            if variant == "cod":
                text = f"Your {merch} order of ₹{amt_str} is out for delivery (Pay on delivery)."
                return _build_sample(
                    sample_id=sample_id, task_type="notification", language="en", channel="commerce_push",
                    text=text, label="BILL_OR_ORDER_ALERT", amount_val=amt_val, amount_str=amt_str,
                    merchant=merch, account=None, template_family="train_notif_bill_cod",
                )
            text = f"{bank} Credit Card {acc} bill of ₹{amt_str} is generated and due on {date}."
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="en", channel="bill_alert",
                text=text, label="BILL_OR_ORDER_ALERT", amount_val=amt_val, amount_str=amt_str,
                merchant=bank, account=acc, template_family="train_notif_bill_cc",
            )
        if language == "hinglish":
            text = f"Aapka {merch} bill ₹{amt_str} {date} tak due hai, jaldi pay karein"
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="hinglish", channel="bill_alert",
                text=text, label="BILL_OR_ORDER_ALERT", amount_val=amt_val, amount_str=amt_str,
                merchant=merch, account=None, template_family="train_notif_bill_hinglish",
            )
        text = f"आपका {merch_hi} बिल ₹{amt_str} देय है, कृपया समय पर भुगतान करें।"
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hi_deva", channel="bill_alert",
            text=text, label="BILL_OR_ORDER_ALERT", amount_val=amt_val, amount_str=amt_str,
            merchant=merch_hi, account=None, template_family="train_notif_bill_hi",
        )

    # SPAM_PROMO_OTP
    otp = _random_otp(rng)
    if language == "en":
        variant = rng.choice(["catalog", "credit", "otp", "phish"])
        if variant == "catalog":
            price = rng.choice([49, 69, 99, 129, 149])
            app = rng.choice(["Zepto", "Blinkit", "Swiggy", "Zomato"])
            text = f"Flat 40% OFF on {app}! Buy Cold Coffee (250 ml) @ ₹{price} today #{rng.randint(10,99)}."
            fam = "train_notif_spam_catalog"
        elif variant == "credit":
            limit = rng.choice(["75,000", "1,20,000", "2,50,000"])
            text = f"Congratulations! Pre-approved personal loan limit of Rs {limit} at 0% EMI. Ref #{rng.randint(100,999)}!"
            fam = "train_notif_spam_credit"
        elif variant == "otp":
            text = f"Your OTP for Rs. {amt_str} transaction at {merch} is {otp}. Do not share with anyone."
            fam = "train_notif_spam_otp"
        else:
            text = f"URGENT: Your {bank} KYC is suspended! Claim Rs {amt_str} reward via bit.ly/kyc-{rng.randint(10,99)}"
            fam = "train_notif_spam_phish"
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="en", channel="promo_spam",
            text=text, label="SPAM_PROMO_OTP", amount_val=None, amount_str=None,
            merchant=None, account=None, template_family=fam, is_adversarial=True,
        )
    if language == "hinglish":
        text = f"Aapka OTP ₹{amt_str} ke transaction ke liye {otp} hai, kisi se share na karein"
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hinglish", channel="promo_spam",
            text=text, label="SPAM_PROMO_OTP", amount_val=None, amount_str=None,
            merchant=None, account=None, template_family="train_notif_spam_hinglish", is_adversarial=True,
        )
    text = f"₹{amt_str} के लेनदेन के लिए आपका ओटीपी {otp} है, इसे किसी से साझा न करें।"
    return _build_sample(
        sample_id=sample_id, task_type="notification", language="hi_deva", channel="promo_spam",
        text=text, label="SPAM_PROMO_OTP", amount_val=None, amount_str=None,
        merchant=None, account=None, template_family="train_notif_spam_hi", is_adversarial=True,
    )


def _generate_train_voice(
    rng: random.Random, sample_id: str, label: str, language: str
) -> EdgeTrainingSample:
    merch = rng.choice(_TRAIN_MERCHANTS)
    merch_hi = rng.choice(_TRAIN_MERCHANTS_HI)
    person = rng.choice(_TRAIN_PERSONS)
    person_hi = rng.choice(_TRAIN_PERSONS_HI)
    amt_val = _random_amount(rng, 20, 6000)
    amt_str = _format_amount(amt_val, rng.choice(["int", "comma"]))

    if label == "EXPENSE":
        if language == "en":
            text = rng.choice([f"Spent ₹{amt_str} at {merch}", f"Paid Rs. {amt_str} for {merch}"])
            return _build_sample(
                sample_id=sample_id, task_type="voice", language="en", channel="voice_clause",
                text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                merchant=merch, account=None, template_family="train_voice_expense_en",
            )
        if language == "hinglish":
            text = f"Maine {merch} par {amt_str} kharch kiye"
            return _build_sample(
                sample_id=sample_id, task_type="voice", language="hinglish", channel="voice_clause",
                text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                merchant=merch, account=None, template_family="train_voice_expense_hinglish",
            )
        text = f"मैंने {merch_hi} पर ₹{amt_str} खर्च किए"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language="hi_deva", channel="voice_clause",
            text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
            merchant=merch_hi, account=None, template_family="train_voice_expense_hi",
        )

    if label == "INCOME":
        if language == "en":
            text = f"Received ₹{amt_str} from {person}"
            return _build_sample(
                sample_id=sample_id, task_type="voice", language="en", channel="voice_clause",
                text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
                merchant=person, account=None, template_family="train_voice_income_en",
            )
        if language == "hinglish":
            text = f"{person} ne mujhe {amt_str} bheje"
            return _build_sample(
                sample_id=sample_id, task_type="voice", language="hinglish", channel="voice_clause",
                text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
                merchant=person, account=None, template_family="train_voice_income_hinglish",
            )
        text = f"{person_hi} ने मुझे ₹{amt_str} भेजे"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language="hi_deva", channel="voice_clause",
            text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
            merchant=person_hi, account=None, template_family="train_voice_income_hi",
        )

    if label == "LENT":
        if language == "en":
            text, m_ent, fam = f"Lent ₹{amt_str} to {person}", person, "train_voice_lent_en"
        elif language == "hinglish":
            text, m_ent, fam = f"Maine {person} ko {amt_str} udhar diye", person, "train_voice_lent_hinglish"
        else:
            text, m_ent, fam = f"मैंने {person_hi} को ₹{amt_str} उधार दिए", person_hi, "train_voice_lent_hi"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="LENT", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=None, template_family=fam,
        )

    if label == "BORROWED":
        if language == "en":
            text, m_ent, fam = f"Borrowed ₹{amt_str} from {person}", person, "train_voice_borrowed_en"
        elif language == "hinglish":
            text, m_ent, fam = f"Maine {person} se {amt_str} udhar liye", person, "train_voice_borrowed_hinglish"
        else:
            text, m_ent, fam = f"मैंने {person_hi} से ₹{amt_str} उधार लिए", person_hi, "train_voice_borrowed_hi"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="BORROWED", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=None, template_family=fam,
        )

    if label == "SPLIT_RETURN":
        if language == "en":
            text, m_ent, fam = f"{person} returned ₹{amt_str} for dinner split", person, "train_voice_split_en"
        elif language == "hinglish":
            text, m_ent, fam = f"{person} ne {amt_str} split ke wapas kiye", person, "train_voice_split_hinglish"
        else:
            text, m_ent, fam = f"{person_hi} ने ₹{amt_str} स्प्लिट के वापस किए", person_hi, "train_voice_split_hi"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="SPLIT_RETURN", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=None, template_family=fam,
        )

    # SAVINGS
    if language == "en":
        text, m_ent, fam = f"Put ₹{amt_str} into SIP savings", "SIP", "train_voice_savings_en"
    elif language == "hinglish":
        text, m_ent, fam = f"Maine {amt_str} SIP me daale", "SIP", "train_voice_savings_hinglish"
    else:
        text, m_ent, fam = f"मैंने ₹{amt_str} बचत खाते में डाले", "बचत खाते", "train_voice_savings_hi"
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
    bank_hi = rng.choice(_EVAL_BANKS_HI)
    acc = rng.choice(_EVAL_ACCOUNTS)
    merch = rng.choice(_EVAL_MERCHANTS)
    merch_hi = rng.choice(_EVAL_MERCHANTS_HI)
    person = rng.choice(_EVAL_PERSONS)
    person_hi = rng.choice(_EVAL_PERSONS_HI)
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

        if language == "hinglish":
            text = rng.choice([
                f"{bank} {acc} se {amt_str} rupaye {merch} ke liye kat gaye ({date})",
                f"Bal ₹{decoy_bal} bacha hai, {merch} pe ₹{amt_str} kharch karne ke baad",
            ])
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="hinglish", channel="bank_sms",
                text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                merchant=merch, account=acc if acc in text else None,
                template_family="eval_ood_notif_hinglish_exp", is_adversarial=True,
                trap_type="hinglish_ood_debit",
            )

        text = rng.choice([
            f"{bank_hi} {acc} से {merch_hi} के लिए {amt_str} रुपये कटे।",
            f"शेष राशि ₹{decoy_bal} है — {merch_hi} पर ₹{amt_str} कटने के बाद।",
        ])
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hi_deva", channel="bank_sms",
            text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
            merchant=merch_hi, account=acc if acc in text else None,
            template_family="eval_ood_notif_hi_exp", is_adversarial=True,
            trap_type="hi_deva_ood_debit",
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
        if language == "hinglish":
            text = f"{person} ne {bank} {acc} me ₹{amt_str} daal diye ({date})"
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="hinglish", channel="upi_push",
                text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
                merchant=person, account=acc, template_family="eval_ood_notif_income_hinglish",
                is_adversarial=True,
            )
        text = f"{bank_hi} {acc} में {person_hi} की ओर से {amt_str} रुपये आए।"
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hi_deva", channel="bank_sms",
            text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
            merchant=person_hi, account=acc, template_family="eval_ood_notif_income_hi",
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
        if language == "hinglish":
            text = f"{merch} ka ₹{amt_str} wala auto-debit balance kam hone se ruk gaya"
            return _build_sample(
                sample_id=sample_id, task_type="notification", language="hinglish", channel="bill_alert",
                text=text, label="BILL_OR_ORDER_ALERT", amount_val=amt_val, amount_str=amt_str,
                merchant=merch, account=None, template_family="eval_ood_notif_bill_hinglish",
                is_adversarial=True,
            )
        text = f"{merch_hi} के {amt_str} रुपये का ऑटो-पेमेंट कम बैलेंस के कारण रुक गया।"
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hi_deva", channel="bill_alert",
            text=text, label="BILL_OR_ORDER_ALERT", amount_val=amt_val, amount_str=amt_str,
            merchant=merch_hi, account=None, template_family="eval_ood_notif_bill_hi",
            is_adversarial=True,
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
    if language == "hinglish":
        text = rng.choice([
            f"₹{amt_str} cashback jeetein aaj hi {merch} recharge karke #{rng.randint(10,99)}",
            f"Aapke {merch} wallet me Rs {amt_str} bonus credit hua hai, abhi use karein!",
        ])
        return _build_sample(
            sample_id=sample_id, task_type="notification", language="hinglish", channel="promo_spam",
            text=text, label="SPAM_PROMO_OTP", amount_val=None, amount_str=None,
            merchant=None, account=None, template_family="eval_ood_notif_spam_hinglish",
            is_adversarial=True, trap_type="disguised_hinglish_promo",
        )
    text = rng.choice([
        f"बधाई हो! आपके वॉलेट में {amt_str} रुपये बोनस मिला है, अभी खर्च करें।",
        f"{merch_hi} पर ₹{amt_str} कैशबैक पाएं, आज ही ऑर्डर करें।",
    ])
    return _build_sample(
        sample_id=sample_id, task_type="notification", language="hi_deva", channel="promo_spam",
        text=text, label="SPAM_PROMO_OTP", amount_val=None, amount_str=None,
        merchant=None, account=None, template_family="eval_ood_notif_spam_hi",
        is_adversarial=True, trap_type="disguised_hi_deva_promo",
    )


def _generate_eval_ood_voice(
    rng: random.Random, sample_id: str, label: str, language: str
) -> EdgeTrainingSample:
    merch = rng.choice(_EVAL_MERCHANTS)
    merch_hi = rng.choice(_EVAL_MERCHANTS_HI)
    person = rng.choice(_EVAL_PERSONS)
    person_hi = rng.choice(_EVAL_PERSONS_HI)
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
        if language == "hinglish":
            text = rng.choice([
                f"kal raat {merch} pe {amt_str} uda diye",
                f"{merch} se {amt_str} ka dinner mangwaya",
            ])
            return _build_sample(
                sample_id=sample_id, task_type="voice", language="hinglish", channel="voice_clause",
                text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
                merchant=merch, account=None, template_family="eval_ood_voice_expense_hinglish",
                is_adversarial=True,
            )
        text = rng.choice([
            f"मैंने {merch_hi} के {amt_str} भेज दिए",
            f"कल रात {merch_hi} वाले भैया को {amt_str} रुपये थमाए",
        ])
        return _build_sample(
            sample_id=sample_id, task_type="voice", language="hi_deva", channel="voice_clause",
            text=text, label="EXPENSE", amount_val=amt_val, amount_str=amt_str,
            merchant=merch_hi, account=None, template_family="eval_ood_voice_expense_hi",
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
        if language == "hinglish":
            text = f"{person} bhai se freelance ke {amt_str} aaye aaj"
            return _build_sample(
                sample_id=sample_id, task_type="voice", language="hinglish", channel="voice_clause",
                text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
                merchant=person, account=None, template_family="eval_ood_voice_income_hinglish",
                is_adversarial=True,
            )
        text = f"{person_hi} से फ्रीलांस के {amt_str} रुपये आए आज"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language="hi_deva", channel="voice_clause",
            text=text, label="INCOME", amount_val=amt_val, amount_str=amt_str,
            merchant=person_hi, account=None, template_family="eval_ood_voice_income_hi",
            is_adversarial=True,
        )

    if label == "LENT":
        if language == "en":
            text, m_ent, fam = f"spotted {person} {amt_str} until payday", person, "eval_ood_voice_lent_en"
        elif language == "hinglish":
            text, m_ent, fam = f"{person} ko kal {amt_str} dekar aaya wapas dega", person, "eval_ood_voice_lent_hinglish"
        else:
            text, m_ent, fam = f"{person_hi} को {amt_str} दिए हैं बाद में लौटाएगा", person_hi, "eval_ood_voice_lent_hi"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="LENT", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=None, template_family=fam, is_adversarial=True,
        )

    if label == "BORROWED":
        if language == "en":
            text, m_ent, fam = f"took {amt_str} from {person} to cover cab fare", person, "eval_ood_voice_borrowed_en"
        elif language == "hinglish":
            text, m_ent, fam = f"{person} se kal {amt_str} udhar pakda", person, "eval_ood_voice_borrowed_hinglish"
        else:
            text, m_ent, fam = f"{person_hi} से कल {amt_str} उधार पकड़े", person_hi, "eval_ood_voice_borrowed_hi"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="BORROWED", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=None, template_family=fam, is_adversarial=True,
        )

    if label == "SPLIT_RETURN":
        if language == "en":
            text, m_ent, fam = f"{person} settled {amt_str} for our coffee tab", person, "eval_ood_voice_split_en"
        elif language == "hinglish":
            text, m_ent, fam = f"{person} bhai ne {amt_str} bheje chai ke", person, "eval_ood_voice_split_hinglish"
        else:
            text, m_ent, fam = f"{person_hi} ने चाय के {amt_str} रुपये लौटाए", person_hi, "eval_ood_voice_split_hi"
        return _build_sample(
            sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
            text=text, label="SPLIT_RETURN", amount_val=amt_val, amount_str=amt_str,
            merchant=m_ent, account=None, template_family=fam, is_adversarial=True,
        )

    # SAVINGS
    if language == "en":
        text, m_ent, fam = f"stashed {amt_str} away in emergency fund", "emergency fund", "eval_ood_voice_savings_en"
    elif language == "hinglish":
        text, m_ent, fam = f"emergency fund me {amt_str} side rakhe", "emergency fund", "eval_ood_voice_savings_hinglish"
    else:
        text, m_ent, fam = f"आपातकालीन फंड में {amt_str} रुपये अलग रखे", "आपातकालीन फंड", "eval_ood_voice_savings_hi"
    return _build_sample(
        sample_id=sample_id, task_type="voice", language=language, channel="voice_clause",
        text=text, label="SAVINGS", amount_val=amt_val, amount_str=amt_str,
        merchant=m_ent, account=None, template_family=fam, is_adversarial=True,
    )


def _sample_language(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.45:
        return "en"
    if r < 0.80:
        return "hinglish"
    return "hi_deva"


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
    if r < 0.28:
        return "EXPENSE"
    if r < 0.44:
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
        is_notif = rng.random() < 0.65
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


def generate_all(output_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Generate eval_hard.jsonl, train.jsonl, and adversarial_contrib_template.jsonl."""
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

    _write_jsonl(output_dir / "eval_hard.jsonl", eval_samples)
    _write_jsonl(output_dir / "train.jsonl", train_samples)
    _write_jsonl(output_dir / "adversarial_contrib_template.jsonl", eval_samples[:10])

    return {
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
    summary = generate_all()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
