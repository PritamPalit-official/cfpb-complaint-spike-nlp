"""Streamlit Triage Dashboard for CFPB Complaint Spike Detection & Escalation NLP."""

from __future__ import annotations

import json

import duckdb
import pandas as pd
import streamlit as st

from cfpbkit.config import DUCKDB_PATH, IMAGES_DIR, SNAPSHOT_PATH
from cfpbkit.data_gen import sanitize_pii, validate_no_raw_pii
from cfpbkit.pipeline import run_pipeline

st.set_page_config(
    page_title="CFPB Complaint Spike & Escalation Triage",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ CFPB Consumer Complaint Spike Detection & Escalation Triage")
st.caption(
    "Vectorized TF-IDF (2,3)-gram surge velocity detector (Z > 2.5) + "
    "interpretable Logistic Regression dispute-risk queue backed by DuckDB."
)

if not DUCKDB_PATH.exists() or not SNAPSHOT_PATH.exists():
    with st.spinner("Building CFPB DuckDB warehouse & running NLP pipeline..."):
        run_pipeline()

snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

# Top KPI row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Complaints Analyzed", f"{snapshot['dataset']['total_complaints']:,}")
k2.metric("Active Surge Phrases (Z>2.5)", str(snapshot["surge_detection"]["flagged_surge_ngrams"]))
k3.metric("Dispute ROC-AUC", f"{snapshot['escalation_model']['roc_auc']:.3f}")
k4.metric("Dispute PR-AUC", f"{snapshot['escalation_model']['pr_auc']:.3f}")
k5.metric("PII Raw Leaks", str(snapshot["pii_audit"]["raw_ssn_leaks"] + snapshot["pii_audit"]["raw_card16_leaks"]))

tab_surge, tab_triage, tab_sandbox, tab_charts = st.tabs(
    ["📈 Surge Monitor", "🚨 High-Risk Triage Queue", "🧪 PII & Risk Scorer", "📊 Pipeline Charts"]
)

con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
try:
    with tab_surge:
        st.subheader("Systemic N-Gram Velocity Alerts (Z-Score > 2.5)")
        surges_df = con.execute("SELECT * FROM vw_active_surge_phrases LIMIT 25").df()
        st.dataframe(surges_df, use_container_width=True, hide_index=True)

        weekly_pulse = con.execute("SELECT * FROM vw_weekly_overall_pulse").df()
        st.subheader("Weekly Complaint Volume & Dispute Rate Pulse")
        st.line_chart(weekly_pulse.set_index("cohort_week")[["dispute_rate_pct", "timely_pct"]])

    with tab_triage:
        st.subheader("Priority Escalation Triage Queue")
        c1, c2, c3 = st.columns(3)
        products = ["All"] + sorted(con.execute("SELECT DISTINCT product FROM triage_queue").df()["product"].tolist())
        sel_prod = c1.selectbox("Product", products)
        sel_tier = c2.selectbox("Risk Tier", ["All", "Critical", "High"])
        min_week = int(c3.slider("Minimum Cohort Week", 1, 26, 18))

        query = "SELECT complaint_id, date_received, cohort_week, product, sub_issue, timely_response, dispute_risk_score, risk_tier, surge_tag, consumer_narrative FROM triage_queue WHERE cohort_week >= ?"
        params: list = [min_week]
        if sel_prod != "All":
            query += " AND product = ?"
            params.append(sel_prod)
        if sel_tier != "All":
            query += " AND risk_tier = ?"
            params.append(sel_tier)
        query += " ORDER BY dispute_risk_score DESC, cohort_week DESC LIMIT 200"

        queue_df = con.execute(query, params).df()
        st.write(f"Showing top `{len(queue_df)}` prioritized complaints matching filters.")
        st.dataframe(queue_df, use_container_width=True, hide_index=True)

    with tab_sandbox:
        st.subheader("Live PII Sanitizer & Redaction Guardrail Check")
        sample_input = st.text_area(
            "Paste raw consumer complaint narrative (SSNs, 16-digit cards, emails, dates will be masked):",
            value="My card 4532-1122-3344-5566 was hit by double billing on 05/20/2026. SSN 123-45-6789 verified by support.",
            height=120,
        )
        sanitized = sanitize_pii(sample_input)
        audit = validate_no_raw_pii([sanitized])
        st.code(sanitized, language="text")
        st.json(audit)

    with tab_charts:
        for fname, title in [
            ("weekly_volume_and_surge.png", "Weekly Volume & Incident Windows"),
            ("ngram_velocity_heatmap.png", "TF-IDF N-Gram Velocity & Surge Heatmap"),
            ("dispute_escalation_roc_pr.png", "Dispute Escalation ROC, PR & Top Keywords"),
        ]:
            img_path = IMAGES_DIR / fname
            if img_path.exists():
                st.subheader(title)
                st.image(str(img_path), use_container_width=True)
finally:
    con.close()
