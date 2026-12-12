-- CFPB Consumer Complaint Spike Detection & Escalation DuckDB Warehouse Schema

CREATE OR REPLACE VIEW vw_weekly_product_metrics AS
SELECT
    cohort_week,
    product,
    COUNT(*) AS complaint_count,
    SUM(is_disputed) AS disputed_count,
    ROUND(AVG(is_disputed) * 100.0, 2) AS dispute_rate_pct,
    ROUND(AVG(is_timely) * 100.0, 2) AS timely_response_pct,
    ROUND(AVG(dispute_risk_score), 4) AS avg_predicted_risk,
    SUM(CASE WHEN risk_tier IN ('High', 'Critical') THEN 1 ELSE 0 END) AS high_risk_queue_count
FROM complaints_scored
GROUP BY cohort_week, product
ORDER BY cohort_week, product;

CREATE OR REPLACE VIEW vw_weekly_overall_pulse AS
SELECT
    cohort_week,
    MIN(date_received) AS week_start_date,
    COUNT(*) AS total_complaints,
    SUM(is_disputed) AS total_disputes,
    ROUND(AVG(is_disputed) * 100.0, 2) AS dispute_rate_pct,
    ROUND(AVG(is_timely) * 100.0, 2) AS timely_pct,
    SUM(CASE WHEN risk_tier = 'Critical' THEN 1 ELSE 0 END) AS critical_cases
FROM complaints_scored
GROUP BY cohort_week
ORDER BY cohort_week;

CREATE OR REPLACE TABLE triage_queue AS
SELECT
    complaint_id,
    date_received,
    cohort_week,
    product,
    sub_issue,
    submitted_via,
    state,
    timely_response,
    consumer_disputed,
    dispute_risk_score,
    risk_tier,
    surge_tag,
    consumer_narrative
FROM complaints_scored
WHERE risk_tier IN ('Critical', 'High')
ORDER BY cohort_week DESC, dispute_risk_score DESC, complaint_id ASC;

CREATE OR REPLACE VIEW vw_active_surge_phrases AS
SELECT
    ngram,
    ngram_order,
    first_flag_week,
    peak_week,
    peak_z_score,
    recent_peak_z,
    baseline_rate_per_1k,
    peak_rate_per_1k,
    max_wow_rate_jump,
    peak_week_mentions,
    total_mentions
FROM ngram_surge_alerts
WHERE is_surge = TRUE
ORDER BY peak_z_score DESC, total_mentions DESC;
