"""DuckDB warehouse builder for CFPB complaints, n-gram surges, and triage queues."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from cfpbkit.config import DUCKDB_PATH, SQL_PATH


def materialize_duckdb_warehouse(
    scored_df: pd.DataFrame,
    surge_summary: pd.DataFrame,
    weekly_z_scores: pd.DataFrame,
    top_risk_keywords: pd.DataFrame,
    db_path: Path = DUCKDB_PATH,
    sql_path: Path = SQL_PATH,
) -> dict[str, int]:
    """Load scored complaints & surge tables into DuckDB and execute SQL views/triage table."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        con.register("scored_df_view", scored_df)
        con.execute("CREATE OR REPLACE TABLE complaints_scored AS SELECT * FROM scored_df_view")

        con.register("surge_summary_view", surge_summary)
        con.execute("CREATE OR REPLACE TABLE ngram_surge_alerts AS SELECT * FROM surge_summary_view")

        # Store top 25 surge n-grams weekly Z-score series in long format for fast Streamlit charting
        top_ngrams = surge_summary.head(25)["ngram"].tolist()
        z_long = (
            weekly_z_scores[top_ngrams]
            .reset_index()
            .melt(id_vars="cohort_week", var_name="ngram", value_name="z_score")
        )
        con.register("z_long_view", z_long)
        con.execute("CREATE OR REPLACE TABLE weekly_ngram_zscores AS SELECT * FROM z_long_view")

        con.register("keywords_view", top_risk_keywords)
        con.execute("CREATE OR REPLACE TABLE escalation_keywords AS SELECT * FROM keywords_view")

        sql_script = sql_path.read_text(encoding="utf-8")
        con.execute(sql_script)

        counts = {
            "complaints_scored_rows": int(con.execute("SELECT COUNT(*) FROM complaints_scored").fetchone()[0]),
            "triage_queue_rows": int(con.execute("SELECT COUNT(*) FROM triage_queue").fetchone()[0]),
            "active_surge_phrases": int(con.execute("SELECT COUNT(*) FROM vw_active_surge_phrases").fetchone()[0]),
            "weekly_pulse_cohorts": int(con.execute("SELECT COUNT(*) FROM vw_weekly_overall_pulse").fetchone()[0]),
        }
        return counts
    finally:
        con.close()
