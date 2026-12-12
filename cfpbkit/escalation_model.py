"""Interpretable Dispute-Risk Escalation Classifier on TF-IDF + product metadata."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from cfpbkit.config import SEED, TRAIN_MAX_WEEK
from cfpbkit.nlp_surge import MASK_STOP_WORDS, clean_narrative_for_nlp


@dataclass
class EscalationModelResult:
    """Trained pipeline, generalization metrics, keywords, and scored dataframe."""

    pipeline: Pipeline
    metrics: dict[str, float | int | str]
    top_risk_keywords: pd.DataFrame
    top_mitigating_keywords: pd.DataFrame
    scored_df: pd.DataFrame
    roc_data: tuple[np.ndarray, np.ndarray]
    pr_data: tuple[np.ndarray, np.ndarray]


def train_escalation_classifier(
    df: pd.DataFrame,
    train_max_week: int = TRAIN_MAX_WEEK,
) -> EscalationModelResult:
    """Train interpretable LogisticRegression on TF-IDF + product metadata and score triage queues."""
    work = df.copy()
    work["clean_narrative"] = work["consumer_narrative"].astype(str).map(clean_narrative_for_nlp)

    feature_cols = ["clean_narrative", "product", "submitted_via", "timely_response"]
    y = work["is_disputed"].astype(int).to_numpy()

    # Chronological holdout when possible (Weeks 1-20 train, Weeks 21-26 test)
    train_mask = work["cohort_week"] <= train_max_week
    test_mask = work["cohort_week"] > train_max_week
    split_mode = f"chronological_weeks_1_{train_max_week}_vs_{train_max_week + 1}_{int(work['cohort_week'].max())}"

    if (
        train_mask.sum() < 100
        or test_mask.sum() < 100
        or len(np.unique(y[train_mask])) < 2
        or len(np.unique(y[test_mask])) < 2
    ):
        train_idx, test_idx = train_test_split(
            np.arange(len(work)), test_size=0.25, random_state=SEED, stratify=y
        )
        train_mask = np.zeros(len(work), dtype=bool)
        train_mask[train_idx] = True
        test_mask = ~train_mask
        split_mode = "stratified_75_25"

    X_train = work.loc[train_mask, feature_cols]
    y_train = y[train_mask]
    X_test = work.loc[test_mask, feature_cols]
    y_test = y[test_mask]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=10,
                    max_features=2500,
                    stop_words=MASK_STOP_WORDS,
                    token_pattern=r"(?u)\b[a-z][a-z]+\b",
                    sublinear_tf=True,
                ),
                "clean_narrative",
            ),
            (
                "meta",
                OneHotEncoder(handle_unknown="ignore"),
                ["product", "submitted_via", "timely_response"],
            ),
        ],
        sparse_threshold=0.8,
    )

    clf = LogisticRegression(
        C=1.5,
        max_iter=1000,
        solver="lbfgs",
        random_state=SEED,
    )

    pipeline = Pipeline(
        steps=[
            ("features", preprocessor),
            ("classifier", clf),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))
    brier = float(brier_score_loss(y_test, y_prob))
    f1 = float(f1_score(y_test, y_pred))
    baseline_prevalence = float(y_test.mean())

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)

    # Extract interpretable coefficients
    feat_names = pipeline.named_steps["features"].get_feature_names_out()
    coefs = pipeline.named_steps["classifier"].coef_[0]
    coef_df = pd.DataFrame(
        {
            "feature": [str(f).replace("text__", "").replace("meta__", "") for f in feat_names],
            "source": ["nlp" if str(f).startswith("text__") else "metadata" for f in feat_names],
            "coefficient": coefs,
            "odds_ratio": np.exp(coefs),
        }
    )

    # Top NLP keywords (plus full feature table)
    nlp_only = coef_df[coef_df["source"] == "nlp"]
    top_risk = (
        nlp_only.sort_values("coefficient", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )
    top_mitigating = (
        nlp_only.sort_values("coefficient", ascending=True)
        .head(10)
        .reset_index(drop=True)
    )

    # Score full dataset for DuckDB triage queue
    all_probs = pipeline.predict_proba(work[feature_cols])[:, 1]
    work["dispute_risk_score"] = np.round(all_probs, 4)
    work["risk_tier"] = pd.cut(
        work["dispute_risk_score"],
        bins=[-0.01, 0.35, 0.55, 0.75, 1.01],
        labels=["Standard", "Elevated", "High", "Critical"],
    ).astype(str)

    metrics = {
        "split_mode": split_mode,
        "train_rows": int(train_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "test_dispute_rate": round(baseline_prevalence, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "pr_lift_over_base": round(pr_auc / max(baseline_prevalence, 1e-6), 2),
        "brier_score": round(brier, 4),
        "f1_at_0_5": round(f1, 4),
        "critical_queue_count": int((work["risk_tier"] == "Critical").sum()),
        "high_or_critical_count": int(work["risk_tier"].isin(["High", "Critical"]).sum()),
    }

    return EscalationModelResult(
        pipeline=pipeline,
        metrics=metrics,
        top_risk_keywords=top_risk,
        top_mitigating_keywords=top_mitigating,
        scored_df=work.drop(columns=["clean_narrative"]),
        roc_data=(fpr, tpr),
        pr_data=(recall, precision),
    )
