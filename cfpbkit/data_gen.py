"""Deterministic CFPB complaint generator, CSV auto-loader, and PII sanitizer."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from cfpbkit.config import (
    BASE_START_DATE,
    CHANNELS,
    CHANNEL_WEIGHTS,
    DEFAULT_N_ROWS,
    N_WEEKS,
    PRODUCT_WEIGHTS,
    PRODUCTS,
    RAW_DATA_DIR,
    SEED,
    US_STATES,
)

# Strict PII detection patterns (raw unredacted artifacts)
RAW_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
RAW_CARD16_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
RAW_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
RAW_PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
RAW_DATE_RE = re.compile(r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b")

# Templates by product for baseline complaint streams
BASELINE_TEMPLATES: dict[str, list[tuple[str, bool]]] = {
    "Credit card": [
        (
            "On XX/XX/XXXX I noticed an unexpected annual fee on card ending in XXXX. "
            "Customer service promised a fee waiver on XX/XX/XXXX but the statement balance still includes the charge.",
            False,
        ),
        (
            "My credit limit was lowered without prior notice on XX/XX/XXXX despite on-time payments for account XXXX. "
            "This damaged my utilization ratio and I received no written explanation.",
            True,
        ),
        (
            "I submitted a billing dispute for an unrecognized subscription on card XXXX-XXXX-XXXX-XXXX dated XX/XX/XXXX. "
            "The provisional credit was reversed without reviewing my cancellation receipt.",
            True,
        ),
        (
            "Reward points earned on travel purchases in XX/XX/XXXX never posted to my account XXXX. "
            "Multiple chat representatives closed my ticket without resolving the missing rewards.",
            False,
        ),
        (
            "Interest rate increased abruptly on XX/XX/XXXX for my revolving balance on card XXXX. "
            "I requested an escalation to compliance after receiving conflicting disclosures.",
            True,
        ),
    ],
    "Digital lending / BNPL": [
        (
            "My installment loan application on XX/XX/XXXX showed approved terms, yet an extra origination fee appeared on agreement XXXX. "
            "Support has not corrected the repayment schedule.",
            True,
        ),
        (
            "Autopay pulled my scheduled installment early on XX/XX/XXXX from bank account XXXX causing an overdraft. "
            "I need written confirmation that late penalties will be waived.",
            False,
        ),
        (
            "After paying off my BNPL plan XXXX in full on XX/XX/XXXX, the portal still reports an open past-due balance. "
            "This erroneous reporting is affecting my credit bureau file.",
            True,
        ),
        (
            "Hard credit inquiry appeared on XX/XX/XXXX even though the prequalification flow promised a soft pull for offer XXXX. "
            "Please remove the unauthorized inquiry immediately.",
            True,
        ),
        (
            "My hardship forbearance request submitted on XX/XX/XXXX for loan XXXX received an automated denial without review. "
            "I uploaded income documentation twice with no human follow-up.",
            False,
        ),
    ],
    "Checking or savings": [
        (
            "A mobile check deposit made on XX/XX/XXXX into checking account XXXX was placed on an extended hold. "
            "No fraud alert was sent and bill payments bounced while funds were frozen.",
            True,
        ),
        (
            "Monthly maintenance fee was assessed on XX/XX/XXXX even though direct deposit requirements for account XXXX were met. "
            "Branch staff acknowledged the error but could not override it.",
            False,
        ),
        (
            "My savings account XXXX was abruptly restricted during routine KYC verification on XX/XX/XXXX. "
            "I submitted government ID and address proof yet remain locked out of my funds.",
            True,
        ),
        (
            "An ACH debit cleared twice in the ledger view on XX/XX/XXXX before settling, triggering overdraft fees on account XXXX. "
            "Reversal of the fees has been pending for ten business days.",
            False,
        ),
        (
            "Promotional cash bonus for opening checking account XXXX on XX/XX/XXXX was denied despite meeting all qualifying criteria. "
            "I am requesting formal escalation and payout review.",
            True,
        ),
    ],
    "UPI / Money transfer": [
        (
            "A peer-to-peer transfer sent on XX/XX/XXXX from wallet XXXX failed to credit the recipient bank. "
            "The transaction status remains stuck in processing while funds left my balance.",
            True,
        ),
        (
            "International remittance initiated on XX/XX/XXXX for reference XXXX applied a hidden markup worse than the quoted FX rate. "
            "Support refused to honor the guaranteed rate screenshot.",
            False,
        ),
        (
            "Instant payout to debit card XXXX on XX/XX/XXXX was flagged by automated compliance and held without notification. "
            "Verification documents were uploaded three days ago.",
            False,
        ),
        (
            "A recurring transfer instruction on account XXXX executed after I disabled it on XX/XX/XXXX. "
            "I demand an audit of the cancellation timestamp and immediate reimbursement.",
            True,
        ),
        (
            "QR merchant payment on XX/XX/XXXX timed out at the terminal for account XXXX, yet my wallet ledger shows settled. "
            "The merchant confirmed they never received settlement.",
            True,
        ),
    ],
}

# Injected Systemic Surge #1: Delayed Refund SLA Outage (Weeks 18-23)
DELAYED_REFUND_TEMPLATES: list[tuple[str, str]] = [
    (
        "Credit card",
        "Merchant issued a full cancellation on XX/XX/XXXX for card XXXX, but a severe delayed refund and refund sla outage has left my credit unposted for over three weeks. Escalation team cited a settlement queue backlog.",
    ),
    (
        "Digital lending / BNPL",
        "Returned the order on XX/XX/XXXX under BNPL plan XXXX, yet I am still being billed due to a delayed refund and missing refund credit. Customer care admitted a refund sla outage across their processor.",
    ),
    (
        "UPI / Money transfer",
        "Failed instant transfer on XX/XX/XXXX from wallet XXXX has been stuck with a delayed refund beyond the 48-hour SLA. Multiple tickets reference a platform refund sla outage and refund backlog weeks.",
    ),
    (
        "Checking or savings",
        "Debit card return processed by merchant on XX/XX/XXXX for account XXXX never settled because of a delayed refund. The bank acknowledged a refund sla outage delaying all provisional refund credits.",
    ),
]

# Injected Systemic Surge #2: Double-Billing / Duplicate-Debit Surge (Weeks 21-26)
DOUBLE_BILLING_TEMPLATES: list[tuple[str, str]] = [
    (
        "Credit card",
        "My statement for card XXXX on XX/XX/XXXX shows double billing for the exact same retail transaction. This duplicate debit posted twice within seconds and triggered an over-limit alert.",
    ),
    (
        "UPI / Money transfer",
        "I experienced a duplicate debit and double billing on XX/XX/XXXX when sending a payment from account XXXX. I was charged twice for one authorization and the duplicate merchant debit has not auto-reversed.",
    ),
    (
        "Digital lending / BNPL",
        "Autopay triggered double billing on XX/XX/XXXX for installment XXXX, pulling two identical payments from my linked checking account. Support confirmed a duplicate debit batch job error.",
    ),
    (
        "Checking or savings",
        "Account XXXX was hit by a duplicate debit on XX/XX/XXXX after a single point-of-sale swipe was charged twice. This double billing pushed my balance negative and caused cascading NSF fees.",
    ),
]

SUB_ISSUES_BY_PRODUCT = {
    "Credit card": ["Billing disputes", "APR or interest rate", "Fee waiver", "Closing/Cancelling account"],
    "Digital lending / BNPL": ["Charged fees or interest", "Autopay glitch", "Credit reporting", "Refund processing"],
    "Checking or savings": ["Deposits and withdrawals", "Account opening/closing", "Overdraft fees", "KYC hold"],
    "UPI / Money transfer": ["Money not available", "Duplicate debit", "Fraud or scam", "Exchange rate discrepancy"],
}


def sanitize_pii(text: str) -> str:
    """Mask raw SSNs, 16-digit card numbers, emails, phone numbers, and raw dates."""
    if not isinstance(text, str):
        return ""
    cleaned = RAW_SSN_RE.sub("XXX-XX-XXXX", text)
    cleaned = RAW_CARD16_RE.sub("XXXX-XXXX-XXXX-XXXX", cleaned)
    cleaned = RAW_EMAIL_RE.sub("XXXX@XXXX", cleaned)
    cleaned = RAW_PHONE_RE.sub("XXX-XXX-XXXX", cleaned)
    cleaned = RAW_DATE_RE.sub("XX/XX/XXXX", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def validate_no_raw_pii(narratives: Iterable[str]) -> dict[str, int]:
    """Audit narratives to guarantee zero raw SSNs, 16-digit cards, emails, phones, or empty rows."""
    raw_ssn = 0
    raw_card16 = 0
    raw_email = 0
    raw_phone = 0
    empty_count = 0
    total = 0

    for text in narratives:
        total += 1
        if not isinstance(text, str) or not text.strip():
            empty_count += 1
            continue
        if RAW_SSN_RE.search(text):
            raw_ssn += 1
        if RAW_CARD16_RE.search(text):
            raw_card16 += 1
        if RAW_EMAIL_RE.search(text):
            raw_email += 1
        if RAW_PHONE_RE.search(text):
            raw_phone += 1

    return {
        "total_checked": total,
        "empty_narratives": empty_count,
        "raw_ssn_leaks": raw_ssn,
        "raw_card16_leaks": raw_card16,
        "raw_email_leaks": raw_email,
        "raw_phone_leaks": raw_phone,
    }


def _load_raw_cfpb_csv(csv_path: Path) -> pd.DataFrame:
    """Load and normalize an external CFPB CSV export from data/raw/."""
    df = pd.read_csv(csv_path, low_memory=False)
    col_map = {
        "Complaint ID": "complaint_id",
        "Date received": "date_received",
        "Product": "product",
        "Sub-issue": "sub_issue",
        "Consumer complaint narrative": "consumer_narrative",
        "Submitted via": "submitted_via",
        "State": "state",
        "Timely response?": "timely_response",
        "Consumer disputed?": "consumer_disputed",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    required = {"consumer_narrative", "product", "date_received"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV {csv_path.name} missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["consumer_narrative"]).copy()
    df["consumer_narrative"] = df["consumer_narrative"].astype(str).map(sanitize_pii)
    df = df[df["consumer_narrative"].str.len() > 0].copy()

    if "complaint_id" not in df.columns:
        df["complaint_id"] = [f"CFPB-{i + 1:06d}" for i in range(len(df))]
    if "sub_issue" not in df.columns:
        df["sub_issue"] = "General inquiry"
    if "submitted_via" not in df.columns:
        df["submitted_via"] = "Web"
    if "state" not in df.columns:
        df["state"] = "CA"
    if "timely_response" not in df.columns:
        df["timely_response"] = "Yes"
    if "consumer_disputed" not in df.columns:
        df["consumer_disputed"] = "No"

    df["date_received"] = pd.to_datetime(df["date_received"], errors="coerce")
    df = df.dropna(subset=["date_received"]).copy()
    min_date = df["date_received"].min()
    df["cohort_week"] = ((df["date_received"] - min_date).dt.days // 7) + 1
    df["date_received"] = df["date_received"].dt.strftime("%Y-%m-%d")
    df["is_disputed"] = df["consumer_disputed"].astype(str).str.strip().str.lower().isin({"yes", "1", "true"}).astype(int)
    df["is_timely"] = df["timely_response"].astype(str).str.strip().str.lower().isin({"yes", "1", "true"}).astype(int)
    df["surge_tag"] = "external_csv"
    return df.reset_index(drop=True)


def generate_synthetic_cfpb_dataset(
    n_rows: int = DEFAULT_N_ROWS,
    seed: int = SEED,
) -> pd.DataFrame:
    """Deterministically generate 50,000 anonymized CFPB complaints across 26 weekly cohorts."""
    rng = np.random.default_rng(seed)
    base_date = pd.Timestamp(BASE_START_DATE)

    # Weekly volume baseline (~1,750/week) + natural uptick during outage/surge weeks
    week_weights = np.ones(N_WEEKS, dtype=float)
    week_weights[17:23] += 0.18  # Weeks 18-23 delayed refund outage volume lift
    week_weights[20:26] += 0.28  # Weeks 21-26 double-billing surge volume lift
    week_weights /= week_weights.sum()

    cohort_weeks = rng.choice(np.arange(1, N_WEEKS + 1), size=n_rows, p=week_weights)
    day_offsets = rng.integers(0, 7, size=n_rows)
    dates = [
        (base_date + pd.Timedelta(days=int((w - 1) * 7 + d))).strftime("%Y-%m-%d")
        for w, d in zip(cohort_weeks, day_offsets)
    ]

    products = rng.choice(PRODUCTS, size=n_rows, p=PRODUCT_WEIGHTS)
    channels = rng.choice(CHANNELS, size=n_rows, p=CHANNEL_WEIGHTS)
    states = rng.choice(US_STATES, size=n_rows)

    # Contextual suffixes that preserve PII masking (XXXX, XX/XX/XXXX)
    mask_suffixes = np.array(
        [
            " Reference ID XXXX logged on XX/XX/XXXX; SSN XXX-XX-XXXX was verified.",
            " Case ticket XXXX remains open since XX/XX/XXXX with no supervisor callback.",
            " Statement cycle XX/XX/XXXX shows balance discrepancy on card XXXX-XXXX-XXXX-XXXX.",
            " Automated chat transcript XXXX archived on XX/XX/XXXX without resolution.",
            " Supporting PDF receipt uploaded on XX/XX/XXXX for reference XXXX.",
        ]
    )
    suffix_indices = rng.integers(0, len(mask_suffixes), size=n_rows)
    u_surge = rng.random(size=n_rows)
    u_dispute = rng.random(size=n_rows)
    u_timely = rng.random(size=n_rows)
    u_tpl = rng.integers(0, 5, size=n_rows)
    u_sub = rng.integers(0, 4, size=n_rows)
    u_refund_tpl = rng.integers(0, len(DELAYED_REFUND_TEMPLATES), size=n_rows)
    u_dbl_tpl = rng.integers(0, len(DOUBLE_BILLING_TEMPLATES), size=n_rows)

    narratives: list[str] = []
    final_products: list[str] = []
    sub_issues: list[str] = []
    timely_flags: list[str] = []
    disputed_flags: list[str] = []
    surge_tags: list[str] = []

    for i in range(n_rows):
        w = int(cohort_weeks[i])
        prod = str(products[i])
        chan = str(channels[i])

        # Determine if complaint belongs to injected surge #2 (Weeks 21-26) or surge #1 (Weeks 18-23)
        # Keep small background noise (0.5%) in earlier weeks so baseline std is realistic
        in_double_window = 21 <= w <= 26
        in_refund_window = 18 <= w <= 23

        surge_tag = "baseline"
        if in_double_window and u_surge[i] < (0.14 + 0.025 * (w - 20)):
            surge_tag = "double_billing_surge"
            prod, core_text = DOUBLE_BILLING_TEMPLATES[int(u_dbl_tpl[i])]
            sub_issue = "Duplicate debit"
            high_risk_template = True
            surge_risk_boost = 2.1
            timely_prob = 0.68
        elif in_refund_window and u_surge[i] > 0.80:
            surge_tag = "delayed_refund_outage"
            prod, core_text = DELAYED_REFUND_TEMPLATES[int(u_refund_tpl[i])]
            sub_issue = "Refund processing"
            high_risk_template = True
            surge_risk_boost = 1.6
            timely_prob = 0.64
        elif not in_double_window and not in_refund_window and u_surge[i] < 0.004:
            # Tiny baseline incidence (~0.4%) for statistical Z-score calibration
            surge_tag = "baseline_edge_double"
            prod, core_text = DOUBLE_BILLING_TEMPLATES[int(u_dbl_tpl[i])]
            sub_issue = "Duplicate debit"
            high_risk_template = True
            surge_risk_boost = 1.5
            timely_prob = 0.82
        elif not in_refund_window and 0.004 <= u_surge[i] < 0.009:
            surge_tag = "baseline_edge_refund"
            prod, core_text = DELAYED_REFUND_TEMPLATES[int(u_refund_tpl[i])]
            sub_issue = "Refund processing"
            high_risk_template = True
            surge_risk_boost = 1.3
            timely_prob = 0.84
        else:
            core_text, high_risk_template = BASELINE_TEMPLATES[prod][int(u_tpl[i])]
            sub_issue = SUB_ISSUES_BY_PRODUCT[prod][int(u_sub[i])]
            surge_risk_boost = 0.0
            timely_prob = 0.91 if not high_risk_template else 0.80

        is_timely = u_timely[i] < timely_prob
        timely_str = "Yes" if is_timely else "No"

        # Logit model for consumer_disputed so classifier learns real interpretable signal
        logit = -2.35
        if high_risk_template:
            logit += 1.45
        if not is_timely:
            logit += 1.55
        if prod in ("Digital lending / BNPL", "UPI / Money transfer"):
            logit += 0.35
        if chan in ("Referral", "Phone"):
            logit += 0.25
        logit += surge_risk_boost

        dispute_prob = 1.0 / (1.0 + np.exp(-logit))
        is_disputed = u_dispute[i] < dispute_prob

        full_text = sanitize_pii(core_text + str(mask_suffixes[int(suffix_indices[i])]))
        narratives.append(full_text)
        final_products.append(prod)
        sub_issues.append(sub_issue)
        timely_flags.append(timely_str)
        disputed_flags.append("Yes" if is_disputed else "No")
        surge_tags.append(surge_tag)

    df = pd.DataFrame(
        {
            "complaint_id": [f"CFPB-2026-{i + 1:06d}" for i in range(n_rows)],
            "date_received": dates,
            "cohort_week": cohort_weeks.astype(int),
            "product": final_products,
            "sub_issue": sub_issues,
            "submitted_via": channels.astype(str),
            "state": states.astype(str),
            "timely_response": timely_flags,
            "consumer_disputed": disputed_flags,
            "is_timely": [1 if x == "Yes" else 0 for x in timely_flags],
            "is_disputed": [1 if x == "Yes" else 0 for x in disputed_flags],
            "surge_tag": surge_tags,
            "consumer_narrative": narratives,
        }
    )
    return df.sort_values(["cohort_week", "date_received", "complaint_id"]).reset_index(drop=True)


def load_or_generate_complaints(
    raw_dir: Path = RAW_DATA_DIR,
    n_rows: int = DEFAULT_N_ROWS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, str]:
    """Auto-load CFPB CSV from data/raw/ if present, else deterministically generate 50k complaints."""
    if raw_dir.exists():
        csv_files = sorted(raw_dir.glob("*.csv"))
        if csv_files:
            df = _load_raw_cfpb_csv(csv_files[0])
            return df, f"csv:{csv_files[0].name}"

    df = generate_synthetic_cfpb_dataset(n_rows=n_rows, seed=seed)
    return df, "synthetic_deterministic_seed_42"
