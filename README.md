# CFPB Consumer Complaint Spike Detection & Escalation NLP Pipeline (`cfpb-complaint-spike-nlp`)

**Live Streamlit App:** [https://pritampalit-official-cfpb-complaint-spike-nlp-app-vzjutr.streamlit.app/](https://pritampalit-official-cfpb-complaint-spike-nlp-app-vzjutr.streamlit.app/)

An end-to-end NLP surge detection, PII sanitization, and dispute-escalation triage pipeline built for retail banking, credit cards, digital lending / BNPL, and real-time payment rails (`UPI / Money transfer`).

## Architecture

1. **CFPB Narrative Warehouse & Auto-Loader (`cfpbkit/data_gen.py`, `sql/cfpb_warehouse.sql`, `cfpbkit/warehouse.py`)**
   - Automatically ingests any raw CFPB CSV dropped into `data/raw/` or deterministically generates **50,000** anonymized banking/card/digital-lending complaints (`seed=42`, **26 weekly cohorts** across `Credit card`, `Checking or savings`, `Digital lending / BNPL`, and `UPI / Money transfer`).
   - Enforces strict PII redaction (`XXXX`, `XXX-XX-XXXX`, `XXXX-XXXX-XXXX-XXXX`, `XX/XX/XXXX`) and runs regex leakage audits guaranteeing **0 raw SSN, 16-digit card, email, or phone leaks** and **0 empty narratives**.
   - Materializes cleaned complaints, surge alerts, weekly velocity Z-scores, and high-priority triage queues inside **DuckDB** (`data/cfpb_warehouse.duckdb`).

2. **Vectorized N-Gram Surge Detector (`cfpbkit/nlp_surge.py`)**
   - Regex-normalizes narratives while preserving PII mask validation.
   - Builds a sparse `TfidfVectorizer(ngram_range=(2, 3), min_df=25, max_features=1200)` feature matrix over `1,200` bi-grams and tri-grams.
   - Computes weekly phrase velocity Z-scores against the pre-incident baseline (Weeks 1–17), flagging systemic spikes above `Z > 2.5` in real time:
     - **Delayed Refund SLA Outage (Weeks 18–23)**: Flagged at **Week 18** (`delayed refund`, `refund sla`, `refund sla outage`, `sla outage` — `Peak Z = 121.957`).
     - **Double-Billing / Duplicate-Debit Surge (Weeks 21–26)**: Flagged at **Week 21** (`double billing`, `duplicate debit` — `Peak Z = 247.898`; `charged twice` — `Peak Z = 114.566`).

3. **Dispute-Risk Escalation Classifier (`cfpbkit/escalation_model.py`)**
   - Trains an interpretable `LogisticRegression` classifier over TF-IDF `(1, 2)`-grams + `OneHotEncoder` product/channel/timeliness metadata using a chronological holdout (`Weeks 1–20` train: `35,620` rows; `Weeks 21–26` out-of-time test: `14,380` rows).
   - Scores all `50,000` complaints into tiered escalation queues (`Critical` / `High` / `Elevated` / `Standard`) in DuckDB.

4. **Visualizations & Streamlit Triage UI (`cfpbkit/charts.py`, `app.py`)**
   - Generates three analytical charts in `images/` and serves an interactive DuckDB-backed Streamlit dashboard (`app.py`) with surge monitoring, filterable triage queues, and a live PII sanitizer sandbox.

---

## Verified Pipeline Metrics (`assets/readout_snapshot.json`)

### Dataset & PII Audit Summary
| Metric | Value |
| --- | --- |
| Source | `synthetic_deterministic_seed_42` |
| Total Complaints | `50,000` (`26` weekly cohorts) |
| Overall Consumer Dispute Rate | `36.47%` |
| Overall Timely Response Rate | `82.31%` |
| Raw PII Leaks (SSN / 16-digit Card / Email / Phone) | `0` / `0` / `0` / `0` |
| DuckDB `triage_queue` Rows (`High` + `Critical`) | `11,679` (`4,534` Critical) |

### Product Breakdown
| Product | Complaints | Dispute Rate | Timely Rate | Avg Predicted Risk |
| --- | ---: | ---: | ---: | ---: |
| Credit card | 15,606 | 33.22% | 82.62% | 0.3304 |
| Checking or savings | 12,880 | 33.80% | 81.89% | 0.3341 |
| Digital lending / BNPL | 12,087 | 39.80% | 82.74% | 0.3917 |
| UPI / Money transfer | 9,427 | 41.21% | 81.81% | 0.4037 |

### Top Vectorized Surge Alerts (`Z > 2.5`)
| N-Gram | First Flagged | Peak Week | Peak Z-Score | Baseline Rate / 1k | Peak Rate / 1k | Total Mentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `double billing` | Week 21 | Week 26 | `247.898` | 3.94 | 313.81 | 3,430 |
| `duplicate debit` | Week 21 | Week 26 | `247.898` | 3.94 | 313.81 | 3,430 |
| `delayed refund` | Week 18 | Week 18 | `121.957` | 6.05 | 209.66 | 3,005 |
| `refund sla` | Week 18 | Week 18 | `121.957` | 6.05 | 209.66 | 3,005 |
| `refund sla outage` | Week 18 | Week 18 | `121.957` | 6.05 | 209.66 | 3,005 |
| `sla outage` | Week 18 | Week 18 | `121.957` | 6.05 | 209.66 | 3,005 |
| `charged twice` | Week 21 | Week 26 | `114.566` | 2.08 | 145.28 | 1,700 |
| `batch job` | Week 21 | Week 26 | `73.271` | 0.95 | 92.53 | 845 |

### Out-of-Time Dispute Escalation Classifier (`Weeks 1–20` → `Weeks 21–26`)
- **ROC-AUC**: `0.838`
- **PR-AUC**: `0.823` (`1.72x` lift over `0.4798` test dispute rate)
- **Brier Score**: `0.161`
- **F1 @ 0.50**: `0.7521`
- **Top Positive Log-Odds Drivers**: `refund` (`+1.30`), `duplicate` (`+1.06`), `settlement automated` (`+0.96`), `duplicate debit` (`+0.89`), `double billing` (`+0.89`), `sla` (`+0.75`)

---

## Visual Readouts

![Weekly Complaint Volume & Incident Windows](images/weekly_volume_and_surge.png)

![N-Gram Velocity Surge Alerts & Heatmap](images/ngram_velocity_heatmap.png)

![Dispute Escalation Classifier Performance](images/dispute_escalation_roc_pr.png)

---

## Quickstart & Testing

```bash
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 1. Run full ETL, NLP surge detector, dispute classifier, DuckDB warehouse, & charts
python -m cfpbkit.pipeline

# 2. Run Pytest contract, PII redaction, surge, and classifier suite (6/6 passing)
pytest -v

# 3. Launch interactive Streamlit triage console
streamlit run app.py
```
