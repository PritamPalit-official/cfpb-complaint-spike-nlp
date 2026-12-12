"""Pytest data contract, PII redaction, n-gram surge, and dispute model tests."""

from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from cfpbkit.config import PRODUCTS, SURGE_Z_THRESHOLD
from cfpbkit.data_gen import (
    generate_synthetic_cfpb_dataset,
    load_or_generate_complaints,
    sanitize_pii,
    validate_no_raw_pii,
)
from cfpbkit.escalation_model import train_escalation_classifier
from cfpbkit.nlp_surge import clean_narrative_for_nlp, detect_ngram_surges
from cfpbkit.warehouse import materialize_duckdb_warehouse


def test_pii_sanitization_masks_ssn_card_email_phone_and_dates() -> None:
    raw_text = (
        "Customer SSN 123-45-6789 used card 4111-2222-3333-4444 and backup 5500 1234 5678 9012 "
        "on 04/15/2026. Contact jane.doe@example.com or (415) 555-0199."
    )
    masked = sanitize_pii(raw_text)
    assert "123-45-6789" not in masked
    assert "4111-2222-3333-4444" not in masked
    assert "5500 1234 5678 9012" not in masked
    assert "jane.doe@example.com" not in masked
    assert "555-0199" not in masked
    assert "04/15/2026" not in masked
    assert "XXX-XX-XXXX" in masked
    assert "XXXX-XXXX-XXXX-XXXX" in masked
    assert "XX/XX/XXXX" in masked

    audit = validate_no_raw_pii([masked])
    assert audit["raw_ssn_leaks"] == 0
    assert audit["raw_card16_leaks"] == 0
    assert audit["raw_email_leaks"] == 0
    assert audit["raw_phone_leaks"] == 0
    assert audit["empty_narratives"] == 0


def test_non_empty_narrative_guardrail() -> None:
    df_bad = pd.DataFrame(
        {
            "cohort_week": [1, 2],
            "consumer_narrative": ["Valid complaint about card XXXX", "   "],
        }
    )
    with pytest.raises(ValueError, match="empty narratives"):
        detect_ngram_surges(df_bad, min_df=1)


def test_csv_autoloader_sanitizes_and_drops_empty_narratives(tmp_path) -> None:
    csv_file = tmp_path / "sample_cfpb.csv"
    pd.DataFrame(
        {
            "Complaint ID": ["C-1", "C-2", "C-3"],
            "Date received": ["2026-01-06", "2026-01-14", "2026-01-20"],
            "Product": ["Credit card", "Credit card", "Checking or savings"],
            "Consumer complaint narrative": [
                "SSN 999-11-2222 charged on card 4111222233334444",
                "   ",
                None,
            ],
            "Timely response?": ["Yes", "Yes", "No"],
            "Consumer disputed?": ["No", "No", "Yes"],
        }
    ).to_csv(csv_file, index=False)

    loaded_df, source = load_or_generate_complaints(raw_dir=tmp_path)
    assert source == "csv:sample_cfpb.csv"
    assert len(loaded_df) == 1
    audit = validate_no_raw_pii(loaded_df["consumer_narrative"])
    assert audit["raw_ssn_leaks"] == 0
    assert audit["raw_card16_leaks"] == 0


def test_deterministic_generation_and_pii_masks() -> None:
    df1 = generate_synthetic_cfpb_dataset(n_rows=2000, seed=42)
    df2 = generate_synthetic_cfpb_dataset(n_rows=2000, seed=42)
    pd.testing.assert_frame_equal(df1, df2)

    assert len(df1) == 2000
    assert set(df1["product"].unique()) == set(PRODUCTS)
    assert df1["cohort_week"].min() == 1
    assert df1["cohort_week"].max() == 26
    assert df1["consumer_narrative"].str.contains("XXXX").all()

    audit = validate_no_raw_pii(df1["consumer_narrative"])
    assert audit["empty_narratives"] == 0
    assert audit["raw_ssn_leaks"] == 0
    assert audit["raw_card16_leaks"] == 0

    cleaned_sample = clean_narrative_for_nlp(df1["consumer_narrative"].iloc[0])
    assert "xxxx" in cleaned_sample


def test_ngram_surge_detection_catches_injected_incidents() -> None:
    df = generate_synthetic_cfpb_dataset(n_rows=12_000, seed=42)
    res = detect_ngram_surges(df, z_threshold=SURGE_Z_THRESHOLD, min_df=15)

    surges = res.surge_summary[res.surge_summary["is_surge"]]
    assert not surges.empty
    surge_phrases = set(surges["ngram"].tolist())

    # Must catch double-billing / duplicate-debit surge (Weeks 21-26)
    double_hits = surges[surges["ngram"].str.contains("double billing|duplicate debit")]
    assert not double_hits.empty, f"Expected double billing/duplicate debit in {surge_phrases}"
    assert (double_hits["peak_z_score"] > SURGE_Z_THRESHOLD).all()
    assert (double_hits["first_flag_week"] >= 21).all()

    # Must catch delayed refund SLA outage (Weeks 18-23)
    refund_hits = surges[surges["ngram"].str.contains("delayed refund|refund sla")]
    assert not refund_hits.empty, f"Expected delayed refund/refund sla in {surge_phrases}"
    assert (refund_hits["peak_z_score"] > SURGE_Z_THRESHOLD).all()
    assert (refund_hits["first_flag_week"] >= 18).all()
    assert (refund_hits["first_flag_week"] <= 23).all()


def test_escalation_classifier_generalizes_and_loads_duckdb(tmp_path) -> None:
    df = generate_synthetic_cfpb_dataset(n_rows=12_000, seed=42)
    surge_res = detect_ngram_surges(df, min_df=15)
    model_res = train_escalation_classifier(df)

    assert model_res.metrics["roc_auc"] >= 0.75
    assert model_res.metrics["pr_auc"] >= 0.45
    assert (model_res.top_risk_keywords["coefficient"] > 0).all()

    db_file = tmp_path / "test_cfpb.duckdb"
    counts = materialize_duckdb_warehouse(
        scored_df=model_res.scored_df,
        surge_summary=surge_res.surge_summary,
        weekly_z_scores=surge_res.weekly_z_scores,
        top_risk_keywords=model_res.top_risk_keywords,
        db_path=db_file,
    )
    assert counts["complaints_scored_rows"] == 12_000
    assert counts["triage_queue_rows"] > 0
    assert counts["active_surge_phrases"] > 0

    con = duckdb.connect(str(db_file), read_only=True)
    try:
        top_row = con.execute("SELECT dispute_risk_score, risk_tier FROM triage_queue LIMIT 1").fetchone()
        assert top_row is not None
        assert top_row[1] in {"Critical", "High"}
    finally:
        con.close()
