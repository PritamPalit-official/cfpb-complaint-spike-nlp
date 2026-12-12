"""End-to-end orchestrator for the CFPB complaint spike detection & escalation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cfpbkit.charts import generate_all_charts
from cfpbkit.config import DEFAULT_N_ROWS, DUCKDB_PATH, IMAGES_DIR, RAW_DATA_DIR, SEED, SNAPSHOT_PATH
from cfpbkit.data_gen import load_or_generate_complaints, validate_no_raw_pii
from cfpbkit.escalation_model import train_escalation_classifier
from cfpbkit.nlp_surge import detect_ngram_surges
from cfpbkit.warehouse import materialize_duckdb_warehouse


def run_pipeline(
    n_rows: int = DEFAULT_N_ROWS,
    seed: int = SEED,
    raw_dir: Path = RAW_DATA_DIR,
    db_path: Path = DUCKDB_PATH,
    images_dir: Path = IMAGES_DIR,
    snapshot_path: Path = SNAPSHOT_PATH,
) -> dict[str, Any]:
    """Execute the full CFPB NLP spike detection, dispute classification, DuckDB, and chart pipeline."""
    df, data_source = load_or_generate_complaints(raw_dir=raw_dir, n_rows=n_rows, seed=seed)
    pii_audit = validate_no_raw_pii(df["consumer_narrative"])

    surge_result = detect_ngram_surges(df)
    model_result = train_escalation_classifier(df)

    warehouse_counts = materialize_duckdb_warehouse(
        scored_df=model_result.scored_df,
        surge_summary=surge_result.surge_summary,
        weekly_z_scores=surge_result.weekly_z_scores,
        top_risk_keywords=model_result.top_risk_keywords,
        db_path=db_path,
    )

    chart_paths = generate_all_charts(
        scored_df=model_result.scored_df,
        surge_result=surge_result,
        model_result=model_result,
        images_dir=images_dir,
    )

    active_surges = surge_result.surge_summary[surge_result.surge_summary["is_surge"]].copy()
    product_stats = (
        model_result.scored_df.groupby("product", as_index=False)
        .agg(
            complaints=("complaint_id", "count"),
            dispute_rate_pct=("is_disputed", lambda s: round(float(s.mean() * 100.0), 2)),
            timely_rate_pct=("is_timely", lambda s: round(float(s.mean() * 100.0), 2)),
            avg_risk_score=("dispute_risk_score", lambda s: round(float(s.mean()), 4)),
        )
        .sort_values("complaints", ascending=False)
        .to_dict(orient="records")
    )

    snapshot: dict[str, Any] = {
        "data_source": data_source,
        "dataset": {
            "total_complaints": int(len(df)),
            "n_weeks": int(df["cohort_week"].nunique()),
            "overall_dispute_rate_pct": round(float(df["is_disputed"].mean() * 100.0), 2),
            "overall_timely_rate_pct": round(float(df["is_timely"].mean() * 100.0), 2),
            "products": product_stats,
        },
        "pii_audit": pii_audit,
        "surge_detection": {
            "z_threshold": 2.5,
            "total_ngrams_tracked": int(len(surge_result.surge_summary)),
            "flagged_surge_ngrams": int(len(active_surges)),
            "top_surge_phrases": active_surges.head(12).to_dict(orient="records"),
        },
        "escalation_model": {
            **model_result.metrics,
            "top_high_risk_keywords": model_result.top_risk_keywords.head(10).to_dict(orient="records"),
            "top_mitigating_keywords": model_result.top_mitigating_keywords.head(6).to_dict(orient="records"),
        },
        "warehouse": warehouse_counts,
        "charts": chart_paths,
    }

    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return snapshot


def main() -> None:
    snapshot = run_pipeline()
    print(json.dumps(snapshot, indent=2))


if __name__ == "__main__":
    main()
