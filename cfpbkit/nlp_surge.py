"""Vectorized N-Gram Surge Detector computing weekly phrase velocity Z-scores."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from cfpbkit.config import BASELINE_MAX_WEEK, SURGE_Z_THRESHOLD
from cfpbkit.data_gen import validate_no_raw_pii

# Preserve PII redaction tokens (XXXX, XX/XX/XXXX) during regex normalization
NON_ALNUM_KEEP_MASKS_RE = re.compile(r"[^a-zA-Z0-9/\s-]+")
WHITESPACE_RE = re.compile(r"\s+")

MASK_STOP_WORDS = sorted(ENGLISH_STOP_WORDS | {"xxxx", "xxx", "xx", "xx/xx/xxxx", "xxxx-xxxx-xxxx-xxxx"})


def clean_narrative_for_nlp(text: str) -> str:
    """Normalize punctuation and whitespace while preserving XXXX and XX/XX/XXXX PII masks."""
    if not isinstance(text, str):
        return ""
    cleaned = NON_ALNUM_KEEP_MASKS_RE.sub(" ", text)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip().lower()
    return cleaned


@dataclass
class SurgeDetectionResult:
    """Outputs from the vectorized TF-IDF n-gram weekly surge detector."""

    vectorizer: TfidfVectorizer
    tfidf_matrix: sparse.csr_matrix
    weekly_z_scores: pd.DataFrame
    weekly_rates_per_1k: pd.DataFrame
    surge_summary: pd.DataFrame
    pii_audit: dict[str, int]


def detect_ngram_surges(
    df: pd.DataFrame,
    z_threshold: float = SURGE_Z_THRESHOLD,
    baseline_max_week: int = BASELINE_MAX_WEEK,
    min_df: int = 25,
    max_features: int = 1200,
) -> SurgeDetectionResult:
    """Build TF-IDF (2,3)-grams and flag weekly phrase velocity spikes with Z-score > threshold."""
    if "consumer_narrative" not in df.columns or "cohort_week" not in df.columns:
        raise ValueError("DataFrame must contain 'consumer_narrative' and 'cohort_week' columns.")

    cleaned_series = df["consumer_narrative"].astype(str).map(clean_narrative_for_nlp)
    pii_audit = validate_no_raw_pii(cleaned_series)
    if pii_audit["empty_narratives"] > 0:
        raise ValueError(f"Found {pii_audit['empty_narratives']} empty narratives after cleaning.")
    if pii_audit["raw_ssn_leaks"] > 0 or pii_audit["raw_card16_leaks"] > 0:
        raise ValueError(f"PII leak detected after cleaning: {pii_audit}")

    vectorizer = TfidfVectorizer(
        ngram_range=(2, 3),
        min_df=min_df,
        max_features=max_features,
        stop_words=MASK_STOP_WORDS,
        token_pattern=r"(?u)\b[a-z][a-z]+\b",
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(cleaned_series)
    feature_names = np.array(vectorizer.get_feature_names_out())

    weeks = np.sort(df["cohort_week"].unique())
    n_weeks = len(weeks)
    week_to_idx = {int(w): idx for idx, w in enumerate(weeks)}
    row_week_idx = df["cohort_week"].map(week_to_idx).to_numpy()

    # Vectorized sparse group aggregation: indicator matrix G of shape (n_weeks, n_rows)
    n_rows = len(df)
    G = sparse.csr_matrix(
        (np.ones(n_rows, dtype=np.float64), (row_week_idx, np.arange(n_rows))),
        shape=(n_weeks, n_rows),
    )
    week_counts = np.asarray(G.sum(axis=1)).ravel()

    # Document presence rate per 1,000 complaints & TF-IDF mass per 1,000 complaints
    presence = (tfidf_matrix > 0).astype(np.float64)
    weekly_doc_hits = (G @ presence).toarray()
    weekly_rate_per_1k = (weekly_doc_hits / week_counts[:, None]) * 1000.0
    weekly_tfidf_mass = ((G @ tfidf_matrix).toarray() / week_counts[:, None]) * 1000.0

    # Baseline calibration (weeks <= baseline_max_week, fallback to first 65% of weeks)
    baseline_mask = weeks <= baseline_max_week
    if baseline_mask.sum() < 4:
        cutoff = max(2, int(np.floor(n_weeks * 0.65)))
        baseline_mask = np.arange(n_weeks) < cutoff

    base_rates = weekly_rate_per_1k[baseline_mask]
    base_mean = base_rates.mean(axis=0)
    # Floor std to 1.25 per 1,000 complaints (~0.125%) to suppress tiny-noise false positives
    base_std = np.maximum(base_rates.std(axis=0, ddof=1), 1.25)

    z_scores = (weekly_rate_per_1k - base_mean[None, :]) / base_std[None, :]
    wow_delta = np.zeros_like(weekly_rate_per_1k)
    wow_delta[1:] = weekly_rate_per_1k[1:] - weekly_rate_per_1k[:-1]

    weekly_z_df = pd.DataFrame(z_scores, index=weeks, columns=feature_names)
    weekly_z_df.index.name = "cohort_week"
    weekly_rates_df = pd.DataFrame(weekly_rate_per_1k, index=weeks, columns=feature_names)
    weekly_rates_df.index.name = "cohort_week"

    # Build summary table of phrases with max Z-score across post-baseline or all weeks
    records: list[dict] = []
    for j, phrase in enumerate(feature_names):
        col_z = z_scores[:, j]
        col_r = weekly_rate_per_1k[:, j]
        col_hits = weekly_doc_hits[:, j]
        col_wow = wow_delta[:, j]

        peak_idx = int(np.argmax(col_z))
        peak_z = float(col_z[peak_idx])
        peak_week = int(weeks[peak_idx])
        peak_rate = float(col_r[peak_idx])
        peak_hits = int(col_hits[peak_idx])
        max_wow_jump = float(np.max(col_wow))

        flagged_indices = np.where((col_z > z_threshold) & (col_hits >= 5))[0]
        is_surge = bool(len(flagged_indices) > 0 and peak_hits >= 15)
        first_flag_week = int(weeks[flagged_indices[0]]) if is_surge else None

        # Check recent active window (last 9 weeks, i.e., weeks 18-26)
        recent_mask = weeks > baseline_max_week
        recent_peak_z = float(col_z[recent_mask].max()) if recent_mask.any() else peak_z
        recent_hits = int(col_hits[recent_mask].sum()) if recent_mask.any() else int(col_hits.sum())

        records.append(
            {
                "ngram": str(phrase),
                "ngram_order": len(str(phrase).split()),
                "is_surge": is_surge,
                "first_flag_week": first_flag_week,
                "peak_week": peak_week,
                "peak_z_score": round(peak_z, 3),
                "recent_peak_z": round(recent_peak_z, 3),
                "baseline_rate_per_1k": round(float(base_mean[j]), 2),
                "peak_rate_per_1k": round(peak_rate, 2),
                "max_wow_rate_jump": round(max_wow_jump, 2),
                "peak_week_mentions": peak_hits,
                "recent_window_mentions": recent_hits,
                "total_mentions": int(col_hits.sum()),
                "peak_tfidf_velocity": round(float(weekly_tfidf_mass[peak_idx, j]), 2),
            }
        )

    surge_summary = (
        pd.DataFrame(records)
        .sort_values(["is_surge", "peak_z_score", "total_mentions"], ascending=[False, False, False])
        .reset_index(drop=True)
    )

    return SurgeDetectionResult(
        vectorizer=vectorizer,
        tfidf_matrix=tfidf_matrix,
        weekly_z_scores=weekly_z_df,
        weekly_rates_per_1k=weekly_rates_df,
        surge_summary=surge_summary,
        pii_audit=pii_audit,
    )
