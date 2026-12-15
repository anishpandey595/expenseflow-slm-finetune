"""Seeded deterministic dataset generator for v2-mobile-encoder.

Generates:
- ``v2-mobile-encoder/data/eval_hard.jsonl`` (1,000 held-out hard adversarial rows)
- ``v2-mobile-encoder/data/train.jsonl`` (25,000 training rows, 0 overlap with eval_hard)
- ``v2-mobile-encoder/data/adversarial_contrib_template.jsonl`` (10 annotated examples)
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from src.bio_tagger import parse_indian_amount, tag_entities
from src.schema import EdgeTrainingSample

TRAIN_COUNT = 25_000
EVAL_COUNT = 1_000
TRAIN_SEED = 202601
EVAL_SEED = 202602

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

# Disjoint pools between train and eval_hard to guarantee true generalization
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
    "komal",
    "Varun",
]

_TRAIN_PERSONS_HI = ["राहुल", "प्रिया", "अमित", "नेहा", "विक्रम", "स्नेहा", "करण", "पूजा"]
_EVAL_PERSONS_HI = ["रोहन", "मीरा", "तरुण", "निशा", "गौरव", "श्रेया"]

_TRAIN_BANKS = ["HDFC", "Axis", "Kotak", "PNB", "BOB", "Canara", "Union Bank", "IndusInd"]
_EVAL_BANKS = ["SBI", "ICICI", "HDFC Bank", "Axis Bank", "Kotak Mahindra", "IDFC First"]

_TRAIN_BANKS_HI = ["एचडीएफसी", "एक्सिस", "कोटक", "पीएनबी", "बैंक ऑफ बड़ौदा"]
_EVAL_BANKS_HI = ["एसबीआई", "आईसीआईसीआई", "आईडीएफसी फर्स्ट"]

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
    """Format numeric amount in varied Indian conventions."""
    if style == "int" and val.is_integer():
        return str(int(val))
    if style == "comma":
        if val >= 1000:
            if val.is_integer():
                return f"{int(val):,}"
            return f"{val:,.2f}"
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
    )


def _generate_notification_sample(
    rng: random.Random,
    *,
    sample_id: str,
    label: str,
    language: str,
    is_eval: bool,
) -> EdgeTrainingSample:
    merchants = _EVAL_MERCHANTS if is_eval else _TRAIN_MERCHANTS
    merchants_hi = _EVAL_MERCHANTS_HI if is_eval else _TRAIN_MERCHANTS_HI
    banks = _EVAL_BANKS if is_eval else _TRAIN_BANKS
    banks_hi = _EVAL_BANKS_HI if is_eval else _TRAIN_BANKS_HI
    accounts = _EVAL_ACCOUNTS if is_eval else _TRAIN_ACCOUNTS

    bank = rng.choice(banks)
    bank_hi = rng.choice(banks_hi)
    acc = rng.choice(accounts)
    merch = rng.choice(merchants)
    merch_hi = rng.choice(merchants_hi)
    date = rng.choice(_DATES)
    ref = _random_ref(rng)
    amt_val = _random_amount(rng, 25, 8500)
    amt_str = _format_amount(amt_val, rng.choice(["int", "comma", "dec2"]))

    if label == "EXPENSE":
        if language == "en":
            variant = rng.choice([
                "sbi_currencyless",
                "icici_trap",
                "bank_sms",
                "upi_push",
                "commerce_order",
            ])
            if variant == "sbi_currencyless":
                amt_str = f"{amt_val:.2f}"
                text = (
                    f"Dear UPI user A/C {acc} debited by {amt_str} on date {date} "
                    f"trf to {merch} Refno {ref}"
                )
                return _build_sample(
                    sample_id=sample_id,
                    task_type="notification",
                    language="en",
                    channel="bank_sms",
                    text=text,
                    label="EXPENSE",
                    amount_val=amt_val,
                    amount_str=amt_str,
                    merchant=merch,
                    account=acc,
                    is_adversarial=True,
                    trap_type="sbi_currencyless_debit",
                )
            if variant == "icici_trap":
                text = (
                    f"ICICI Bank Acct {acc} debited for Rs {amt_str} on {date}; "
                    f"{merch} credited. UPI:{ref}"
                )
                return _build_sample(
                    sample_id=sample_id,
                    task_type="notification",
                    language="en",
                    channel="bank_sms",
                    text=text,
                    label="EXPENSE",
                    amount_val=amt_val,
                    amount_str=amt_str,
                    merchant=merch,
                    account=acc,
                    is_adversarial=True,
                    trap_type="icici_own_debit_merch_credit",
                )
            if variant == "bank_sms":
                curr = rng.choice(["Rs.", "INR", "₹"])
                text = (
                    f"{curr} {amt_str} spent on {bank} Card {acc} at {merch} "
                    f"on {date}. Avl Bal Rs 24,500.00"
                )
                return _build_sample(
                    sample_id=sample_id,
                    task_type="notification",
                    language="en",
                    channel="bank_sms",
                    text=text,
                    label="EXPENSE",
                    amount_val=amt_val,
                    amount_str=amt_str,
                    merchant=merch,
                    account=acc,
                )
            if variant == "upi_push":
                app = rng.choice(["Google Pay", "PhonePe", "Paytm"])
                curr = rng.choice(["₹", "Rs."])
                text = f"Paid {curr}{amt_str} to {merch} via {app} from {acc}"
                return _build_sample(
                    sample_id=sample_id,
                    task_type="notification",
                    language="en",
                    channel="upi_push",
                    text=text,
                    label="EXPENSE",
                    amount_val=amt_val,
                    amount_str=amt_str,
                    merchant=merch,
                    account=acc,
                )
            app_merch = rng.choice(["Zepto", "Blinkit", "Swiggy", "Zomato"])
            text = f"Order confirmed! Paid ₹{amt_str} on {app_merch} for your order #{rng.randint(1000,9999)}"
            return _build_sample(
                sample_id=sample_id,
                task_type="notification",
                language="en",
                channel="commerce_push",
                text=text,
                label="EXPENSE",
                amount_val=amt_val,
                amount_str=amt_str,
                merchant=app_merch,
                account=None,
            )

        if language == "hinglish":
            tpl = rng.choice([
                f"Aapke {bank} A/c {acc} se Rs.{amt_str} {merch} ko UPI se transfer hue Ref {ref}",
                f"PhonePe par {merch} ko ₹{amt_str} payment successful hua",
                f"GPay: {merch} ko ₹{amt_str} bheje gaye A/c {acc} se",
                f"{merch} order confirmed! ₹{amt_str} pay ho gaye",
            ])
            ch = "upi_push" if ("PhonePe" in tpl or "GPay" in tpl) else "bank_sms"
            return _build_sample(
                sample_id=sample_id,
                task_type="notification",
                language="hinglish",
                channel=ch,
                text=tpl,
                label="EXPENSE",
                amount_val=amt_val,
                amount_str=amt_str,
                merchant=merch,
                account=acc if acc in tpl else None,
            )

        # hi_deva
        tpl = rng.choice([
            f"{bank_hi} खाते {acc} से ₹{amt_str} {merch_hi} को यूपीआई द्वारा भेजे गए।",
            f"गूगल पे से {merch_hi} को ₹{amt_str} का भुगतान सफल रहा।",
            f"फ़ोनपे: {merch_hi} को ₹{amt_str} पेमेंट पूरा हुआ, खाता {acc}।",
        ])
        ch = "bank_sms" if bank_hi in tpl else "upi_push"
        return _build_sample(
            sample_id=sample_id,
            task_type="notification",
            language="hi_deva",
            channel=ch,
            text=tpl,
            label="EXPENSE",
            amount_val=amt_val,
            amount_str=amt_str,
            merchant=merch_hi,
            account=acc if acc in tpl else None,
        )

    if label == "INCOME":
        sender = rng.choice(_EVAL_PERSONS if is_eval else _TRAIN_PERSONS)
        sender_hi = rng.choice(_EVAL_PERSONS_HI if is_eval else _TRAIN_PERSONS_HI)
        if language == "en":
            variant = rng.choice(["bank_cr", "upi_recv", "refund"])
            if variant == "bank_cr":
                text = f"{bank} A/c {acc} credited with INR {amt_str} on {date} from {sender} Ref {ref}"
                return _build_sample(
                    sample_id=sample_id,
                    task_type="notification",
                    language="en",
                    channel="bank_sms",
                    text=text,
                    label="INCOME",
                    amount_val=amt_val,
                    amount_str=amt_str,
                    merchant=sender,
                    account=acc,
                )
            if variant == "upi_recv":
                app = rng.choice(["Google Pay", "PhonePe", "Paytm"])
                text = f"Received ₹{amt_str} from {sender} via {app} into {acc}"
                return _build_sample(
                    sample_id=sample_id,
                    task_type="notification",
                    language="en",
                    channel="upi_push",
                    text=text,
                    label="INCOME",
                    amount_val=amt_val,
                    amount_str=amt_str,
                    merchant=sender,
                    account=acc,
                )
            text = f"Refund of Rs.{amt_str} from {merch} credited to {bank} A/c {acc}"
            return _build_sample(
                sample_id=sample_id,
                task_type="notification",
                language="en",
                channel="bank_sms",
                text=text,
                label="INCOME",
                amount_val=amt_val,
                amount_str=amt_str,
                merchant=merch,
                account=acc,
            )

        if language == "hinglish":
            text = rng.choice([
                f"Aapke {bank} A/c {acc} me {sender} se ₹{amt_str} jama hue Ref {ref}",
                f"PhonePe: {sender} ne aapko ₹{amt_str} bheje",
                f"{merch} se ₹{amt_str} ka refund A/c {acc} me credit hua",
            ])
            m_ent = merch if merch in text else sender
            return _build_sample(
                sample_id=sample_id,
                task_type="notification",
                language="hinglish",
                channel="upi_push" if "PhonePe" in text else "bank_sms",
                text=text,
                label="INCOME",
                amount_val=amt_val,
                amount_str=amt_str,
                merchant=m_ent,
                account=acc if acc in text else None,
            )

        text = rng.choice([
            f"{bank_hi} खाते {acc} में {sender_hi} से ₹{amt_str} जमा हुए।",
            f"गूगल पे पर {sender_hi} ने आपको ₹{amt_str} भेजे।",
        ])
        return _build_sample(
            sample_id=sample_id,
            task_type="notification",
            language="hi_deva",
            channel="bank_sms" if bank_hi in text else "upi_push",
            text=text,
            label="INCOME",
            amount_val=amt_val,
            amount_str=amt_str,
            merchant=sender_hi,
            account=acc if acc in text else None,
        )

    if label == "BILL_OR_ORDER_ALERT":
        if language == "en":
            variant = rng.choice(["jio_expiry", "failed_autopay", "bill_due", "cod_order", "recharge_phrase"])
            if variant == "jio_expiry":
                plan_amt = float(rng.choice([239, 299, 349, 666, 749]))
                plan_str = str(int(plan_amt))
                text = (
                    f"Jio Alert: Your plan expires in {rng.randint(1, 3)} days. "
                    f"Recharge with Rs. {plan_str} to avoid service interruption."
                )
                return _build_sample(
                    sample_id=sample_id,
                    task_type="notification",
                    language="en",
                    channel="bill_alert",
                    text=text,
                    label="BILL_OR_ORDER_ALERT",
                    amount_val=plan_amt,
                    amount_str=plan_str,
                    merchant="Jio",
                    account=None,
                    is_adversarial=True,
                    trap_type="expiry_alert",
                )
            if variant == "failed_autopay":
                sub = rng.choice(["Spotify", "Netflix", "YouTube Premium", "Apple One"])
                sub_amt = float(rng.choice([119, 149, 199, 649]))
                sub_str = str(int(sub_amt))
                text = (
                    f"Autopay of Rs. {sub_str} for {sub} on {bank} A/c {acc} "
                    f"failed due to insufficient balance."
                )
                return _build_sample(
                    sample_id=sample_id,
                    task_type="notification",
                    language="en",
                    channel="bill_alert",
                    text=text,
                    label="BILL_OR_ORDER_ALERT",
                    amount_val=sub_amt,
                    amount_str=sub_str,
                    merchant=sub,
                    account=acc,
                    is_adversarial=True,
                    trap_type="failed_autopay",
                )
            if variant == "recharge_phrase":
                telco = "Jio" if is_eval else rng.choice(["Airtel", "Vi", "BSNL", "Tata Play"])
                p_amt = 299.0 if is_eval else float(rng.choice([199, 249, 399, 499]))
                p_str = str(int(p_amt))
                suffix = "" if is_eval else f" due {date}"
                text = f"{telco} recharge {p_str}{suffix}".strip()
                return _build_sample(
                    sample_id=sample_id,
                    task_type="notification",
                    language="en",
                    channel="bill_alert",
                    text=text,
                    label="BILL_OR_ORDER_ALERT",
                    amount_val=p_amt,
                    amount_str=p_str,
                    merchant=telco,
                    account=None,
                    is_adversarial=True,
                    trap_type="dual_head_same_phrase",
                )
            if variant == "cod_order":
                text = f"Your {merch} order of ₹{amt_str} is out for delivery (Pay on delivery)."
                return _build_sample(
                    sample_id=sample_id,
                    task_type="notification",
                    language="en",
                    channel="commerce_push",
                    text=text,
                    label="BILL_OR_ORDER_ALERT",
                    amount_val=amt_val,
                    amount_str=amt_str,
                    merchant=merch,
                    account=None,
                )
            text = f"{bank} Credit Card {acc} bill of ₹{amt_str} is generated and due on {date}."
            return _build_sample(
                sample_id=sample_id,
                task_type="notification",
                language="en",
                channel="bill_alert",
                text=text,
                label="BILL_OR_ORDER_ALERT",
                amount_val=amt_val,
                amount_str=amt_str,
                merchant=bank,
                account=acc,
            )

        if language == "hinglish":
            text = rng.choice([
                f"Aapka {merch} bill ₹{amt_str} {date} tak due hai, jaldi pay karein",
                f"Spotify autopay ₹{amt_str} fail ho gaya A/c {acc} me balance kam hai",
                f"Jio plan khatam hone wala hai, Rs.{amt_str} ka recharge karwayein",
            ])
            m_ent = "Spotify" if "Spotify" in text else ("Jio" if "Jio" in text else merch)
            return _build_sample(
                sample_id=sample_id,
                task_type="notification",
                language="hinglish",
                channel="bill_alert",
                text=text,
                label="BILL_OR_ORDER_ALERT",
                amount_val=amt_val,
                amount_str=amt_str,
                merchant=m_ent,
                account=acc if acc in text else None,
            )

        text = rng.choice([
            f"आपका {merch_hi} बिल ₹{amt_str} देय है, कृपया समय पर भुगतान करें।",
            f"आपका {merch_hi} ऑर्डर ₹{amt_str} डिलीवरी के लिए निकल चुका है।",
        ])
        return _build_sample(
            sample_id=sample_id,
            task_type="notification",
            language="hi_deva",
            channel="bill_alert",
            text=text,
            label="BILL_OR_ORDER_ALERT",
            amount_val=amt_val,
            amount_str=amt_str,
            merchant=merch_hi,
            account=None,
        )

    # SPAM_PROMO_OTP: strictly 100% 'O' BIO tags
    otp = _random_otp(rng)
    if language == "en":
        variant = rng.choice(["zepto_promo", "snapmint_trap", "otp_amount", "phishing"])
        if variant == "zepto_promo":
            price = rng.choice([49, 69, 99, 129, 149])
            app = rng.choice(["Zepto", "Blinkit", "Swiggy Instamart", "Zomato"])
            text = rng.choice([
                f"When energy dips, munch on this Buy RiteBite Choco Berry Bar (50 gm) @ ₹{price} on {app} #{rng.randint(10,99)}",
                f"{app}: Craving snacks? Grab fresh combos starting @ ₹{price} only! Order now.",
                f"Flat 40% OFF on {app}! Buy Cold Coffee (250 ml) @ ₹{price} today.",
            ])
            trap = "catalog_price_tag_promo"
        elif variant == "snapmint_trap":
            limit = rng.choice(["60,000", "75,000", "1,20,000", "2,50,000"])
            text = (
                f"Congratulations! You have unlocked Snapmint credit eligibility of Rs {limit} "
                f"at 0% EMI. Claim ref #{rng.randint(100,999)}!"
            )
            trap = "credit_eligibility_trap"
        elif variant == "otp_amount":
            text = (
                f"Your OTP for Rs. {amt_str} transaction at {merch} is {otp}. "
                f"Do not share with anyone."
            )
            trap = "otp_with_amount"
        else:
            text = (
                f"URGENT: Your {bank} KYC is suspended! Claim Rs {amt_str} cashback "
                f"or avoid penalty via bit.ly/kyc-update-{rng.randint(10,99)}"
            )
            trap = "phishing_spoof"
        return _build_sample(
            sample_id=sample_id,
            task_type="notification",
            language="en",
            channel="promo_spam",
            text=text,
            label="SPAM_PROMO_OTP",
            amount_val=None,
            amount_str=None,
            merchant=None,
            account=None,
            is_adversarial=True,
            trap_type=trap,
        )

    if language == "hinglish":
        text = rng.choice([
            f"Aapka OTP ₹{amt_str} ke transaction ke liye {otp} hai, kisi se share na karein",
            f"Badhai ho! Aapko Snapmint se Rs 60,000 ka credit limit offer mila hai #{rng.randint(10,99)}",
            f"Zepto dhamaka offer: Fresh snacks sirf @ ₹{rng.choice([49,69,99])} me, abhi order karein!",
        ])
        return _build_sample(
            sample_id=sample_id,
            task_type="notification",
            language="hinglish",
            channel="promo_spam",
            text=text,
            label="SPAM_PROMO_OTP",
            amount_val=None,
            amount_str=None,
            merchant=None,
            account=None,
            is_adversarial=True,
            trap_type="hinglish_spam_otp",
        )

    text = rng.choice([
        f"₹{amt_str} के लेनदेन के लिए आपका ओटीपी {otp} है, इसे किसी से साझा न करें।",
        f"बधाई हो! आपको ₹60,000 का प्री-अप्रूव्ड क्रेडिट ऑफर मिला है, अभी आवेदन करें।",
        f"ज़ेप्टो ऑफर: ताज़ा स्नैक्स सिर्फ ₹{rng.choice([49,69,99])} में, अभी खरीदें!",
    ])
    return _build_sample(
        sample_id=sample_id,
        task_type="notification",
        language="hi_deva",
        channel="promo_spam",
        text=text,
        label="SPAM_PROMO_OTP",
        amount_val=None,
        amount_str=None,
        merchant=None,
        account=None,
        is_adversarial=True,
        trap_type="hi_deva_spam_otp",
    )


def _generate_voice_sample(
    rng: random.Random,
    *,
    sample_id: str,
    label: str,
    language: str,
    is_eval: bool,
) -> EdgeTrainingSample:
    merchants = _EVAL_MERCHANTS if is_eval else _TRAIN_MERCHANTS
    merchants_hi = _EVAL_MERCHANTS_HI if is_eval else _TRAIN_MERCHANTS_HI
    persons = _EVAL_PERSONS if is_eval else _TRAIN_PERSONS
    persons_hi = _EVAL_PERSONS_HI if is_eval else _TRAIN_PERSONS_HI

    merch = rng.choice(merchants)
    merch_hi = rng.choice(merchants_hi)
    person = rng.choice(persons)
    person_hi = rng.choice(persons_hi)
    amt_val = _random_amount(rng, 20, 6000)
    amt_str = _format_amount(amt_val, rng.choice(["int", "comma"]))

    if label == "EXPENSE":
        if language == "en":
            if is_eval and rng.random() < 0.08:
                text = "Jio recharge 299"
                return _build_sample(
                    sample_id=sample_id,
                    task_type="voice",
                    language="en",
                    channel="voice_clause",
                    text=text,
                    label="EXPENSE",
                    amount_val=299.0,
                    amount_str="299",
                    merchant="Jio",
                    account=None,
                    is_adversarial=True,
                    trap_type="dual_head_same_phrase",
                )
            text = rng.choice([
                f"Spent ₹{amt_str} at {merch}",
                f"Paid Rs. {amt_str} for {merch}",
                f"Bought groceries from {merch} for {amt_str}",
            ])
            return _build_sample(
                sample_id=sample_id,
                task_type="voice",
                language="en",
                channel="voice_clause",
                text=text,
                label="EXPENSE",
                amount_val=amt_val,
                amount_str=amt_str,
                merchant=merch,
                account=None,
            )
        if language == "hinglish":
            text = rng.choice([
                f"Maine {merch} par {amt_str} kharch kiye",
                f"{merch} ko {amt_str} rupaye diye",
                f"Aaj {merch} me ₹{amt_str} lag gaye",
            ])
            return _build_sample(
                sample_id=sample_id,
                task_type="voice",
                language="hinglish",
                channel="voice_clause",
                text=text,
                label="EXPENSE",
                amount_val=amt_val,
                amount_str=amt_str,
                merchant=merch,
                account=None,
            )
        text = rng.choice([
            f"मैंने {merch_hi} पर ₹{amt_str} खर्च किए",
            f"{merch_hi} को ₹{amt_str} दिए",
        ])
        return _build_sample(
            sample_id=sample_id,
            task_type="voice",
            language="hi_deva",
            channel="voice_clause",
            text=text,
            label="EXPENSE",
            amount_val=amt_val,
            amount_str=amt_str,
            merchant=merch_hi,
            account=None,
        )

    if label == "INCOME":
        if language == "en":
            text = rng.choice([
                f"Received ₹{amt_str} from {person}",
                f"Got freelance payment {amt_str} from {merch}",
            ])
            m_ent = person if person in text else merch
            return _build_sample(
                sample_id=sample_id,
                task_type="voice",
                language="en",
                channel="voice_clause",
                text=text,
                label="INCOME",
                amount_val=amt_val,
                amount_str=amt_str,
                merchant=m_ent,
                account=None,
            )
        if language == "hinglish":
            text = rng.choice([
                f"{person} ne mujhe {amt_str} bheje",
                f"{person} se {amt_str} rupaye mile",
                f"Salary aayi {amt_str}",
            ])
            m_ent = person if person in text else None
            return _build_sample(
                sample_id=sample_id,
                task_type="voice",
                language="hinglish",
                channel="voice_clause",
                text=text,
                label="INCOME",
                amount_val=amt_val,
                amount_str=amt_str,
                merchant=m_ent,
                account=None,
            )
        text = rng.choice([
            f"{person_hi} ने मुझे ₹{amt_str} भेजे",
            f"सैलरी आई ₹{amt_str}",
        ])
        m_ent = person_hi if person_hi in text else None
        return _build_sample(
            sample_id=sample_id,
            task_type="voice",
            language="hi_deva",
            channel="voice_clause",
            text=text,
            label="INCOME",
            amount_val=amt_val,
            amount_str=amt_str,
            merchant=m_ent,
            account=None,
        )

    if label == "LENT":
        if language == "en":
            text = f"Lent ₹{amt_str} to {person}"
        elif language == "hinglish":
            text = f"Maine {person} ko {amt_str} udhar diye"
        else:
            text = f"मैंने {person_hi} को ₹{amt_str} उधार दिए"
        m_ent = person_hi if language == "hi_deva" else person
        return _build_sample(
            sample_id=sample_id,
            task_type="voice",
            language=language,
            channel="voice_clause",
            text=text,
            label="LENT",
            amount_val=amt_val,
            amount_str=amt_str,
            merchant=m_ent,
            account=None,
        )

    if label == "BORROWED":
        if language == "en":
            text = f"Borrowed ₹{amt_str} from {person}"
        elif language == "hinglish":
            text = f"Maine {person} se {amt_str} udhar liye"
        else:
            text = f"मैंने {person_hi} से ₹{amt_str} उधार लिए"
        m_ent = person_hi if language == "hi_deva" else person
        return _build_sample(
            sample_id=sample_id,
            task_type="voice",
            language=language,
            channel="voice_clause",
            text=text,
            label="BORROWED",
            amount_val=amt_val,
            amount_str=amt_str,
            merchant=m_ent,
            account=None,
        )

    if label == "SPLIT_RETURN":
        if language == "en":
            text = f"{person} returned ₹{amt_str} for dinner split"
        elif language == "hinglish":
            text = f"{person} ne {amt_str} split ke wapas kiye"
        else:
            text = f"{person_hi} ने ₹{amt_str} स्प्लिट के वापस किए"
        m_ent = person_hi if language == "hi_deva" else person
        return _build_sample(
            sample_id=sample_id,
            task_type="voice",
            language=language,
            channel="voice_clause",
            text=text,
            label="SPLIT_RETURN",
            amount_val=amt_val,
            amount_str=amt_str,
            merchant=m_ent,
            account=None,
        )

    # SAVINGS
    if language == "en":
        text = rng.choice([
            f"Put ₹{amt_str} into SIP savings",
            f"Transferred Rs. {amt_str} to emergency fund",
        ])
        m_ent = "SIP" if "SIP" in text else "emergency fund"
    elif language == "hinglish":
        text = rng.choice([
            f"Maine {amt_str} SIP me daale",
            f"{amt_str} rupaye RD savings me rakhe",
        ])
        m_ent = "SIP" if "SIP" in text else "RD"
    else:
        text = rng.choice([
            f"मैंने ₹{amt_str} बचत खाते में डाले",
            f"₹{amt_str} एसआईपी में जमा किए",
        ])
        m_ent = "बचत खाते" if "बचत" in text else "एसआईपी"

    return _build_sample(
        sample_id=sample_id,
        task_type="voice",
        language=language,
        channel="voice_clause",
        text=text,
        label="SAVINGS",
        amount_val=amt_val,
        amount_str=amt_str,
        merchant=m_ent,
        account=None,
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

    # Guaranteed canonical adversarial anchors in eval_hard
    if is_eval:
        anchors = [
            _build_sample(
                sample_id=f"{prefix}_0001",
                task_type="notification",
                language="en",
                channel="bank_sms",
                text="Dear UPI user A/C X3266 debited by 51.00 on date 14Dec26 trf to Pankaj Sehgal Refno 634812345678",
                label="EXPENSE",
                amount_val=51.0,
                amount_str="51.00",
                merchant="Pankaj Sehgal",
                account="X3266",
                is_adversarial=True,
                trap_type="sbi_currencyless_debit",
            ),
            _build_sample(
                sample_id=f"{prefix}_0002",
                task_type="notification",
                language="en",
                channel="bank_sms",
                text="ICICI Bank Acct XX4821 debited for Rs 450.00 on 15-Dec-26; Zepto Marketplace credited. UPI:634819283746",
                label="EXPENSE",
                amount_val=450.0,
                amount_str="450.00",
                merchant="Zepto Marketplace",
                account="XX4821",
                is_adversarial=True,
                trap_type="icici_own_debit_merch_credit",
            ),
            _build_sample(
                sample_id=f"{prefix}_0003",
                task_type="notification",
                language="en",
                channel="promo_spam",
                text="When energy dips, munch on this Buy RiteBite Choco Berry Bar (50 gm) @ ₹69",
                label="SPAM_PROMO_OTP",
                amount_val=None,
                amount_str=None,
                merchant=None,
                account=None,
                is_adversarial=True,
                trap_type="catalog_price_tag_promo",
            ),
            _build_sample(
                sample_id=f"{prefix}_0004",
                task_type="notification",
                language="en",
                channel="bill_alert",
                text="Jio recharge 299",
                label="BILL_OR_ORDER_ALERT",
                amount_val=299.0,
                amount_str="299",
                merchant="Jio",
                account=None,
                is_adversarial=True,
                trap_type="dual_head_same_phrase",
            ),
            _build_sample(
                sample_id=f"{prefix}_0005",
                task_type="voice",
                language="en",
                channel="voice_clause",
                text="Jio recharge 299",
                label="EXPENSE",
                amount_val=299.0,
                amount_str="299",
                merchant="Jio",
                account=None,
                is_adversarial=True,
                trap_type="dual_head_same_phrase",
            ),
            _build_sample(
                sample_id=f"{prefix}_0006",
                task_type="notification",
                language="en",
                channel="promo_spam",
                text="Congratulations! You are eligible for Snapmint credit limit of Rs 60,000. Apply today!",
                label="SPAM_PROMO_OTP",
                amount_val=None,
                amount_str=None,
                merchant=None,
                account=None,
                is_adversarial=True,
                trap_type="credit_eligibility_trap",
            ),
        ]
        for a in anchors:
            samples.append(a)
            seen_norm.add(normalize_text(a.text))

    attempts = 0
    max_attempts = count * 30
    while len(samples) < count and attempts < max_attempts:
        attempts += 1
        idx = len(samples) + 1
        sample_id = f"{prefix}_{idx:05d}"
        is_notif = rng.random() < 0.65
        lang = _sample_language(rng)

        if is_notif:
            lbl = _sample_notif_label(rng)
            sample = _generate_notification_sample(
                rng, sample_id=sample_id, label=lbl, language=lang, is_eval=is_eval
            )
        else:
            lbl = _sample_voice_label(rng)
            sample = _generate_voice_sample(
                rng, sample_id=sample_id, label=lbl, language=lang, is_eval=is_eval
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
        raise AssertionError(f"Train/Eval leakage detected: {len(overlap)} overlapping texts")

    eval_path = output_dir / "eval_hard.jsonl"
    train_path = output_dir / "train.jsonl"
    contrib_path = output_dir / "adversarial_contrib_template.jsonl"

    _write_jsonl(eval_path, eval_samples)
    _write_jsonl(train_path, train_samples)
    _write_jsonl(contrib_path, eval_samples[:10])

    return {
        "train_count": len(train_samples),
        "eval_count": len(eval_samples),
        "overlap_count": len(overlap),
        "train_tasks": dict(Counter(s.task_type for s in train_samples)),
        "eval_tasks": dict(Counter(s.task_type for s in eval_samples)),
        "train_languages": dict(Counter(s.language for s in train_samples)),
        "eval_languages": dict(Counter(s.language for s in eval_samples)),
        "train_notif_labels": dict(
            Counter(s.label for s in train_samples if s.task_type == "notification")
        ),
        "train_voice_labels": dict(
            Counter(s.label for s in train_samples if s.task_type == "voice")
        ),
        "eval_notif_labels": dict(
            Counter(s.label for s in eval_samples if s.task_type == "notification")
        ),
        "eval_voice_labels": dict(
            Counter(s.label for s in eval_samples if s.task_type == "voice")
        ),
    }


if __name__ == "__main__":
    summary = generate_all()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
