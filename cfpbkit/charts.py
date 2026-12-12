"""Publication-quality matplotlib/seaborn charts for CFPB NLP spike detection."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from cfpbkit.config import IMAGES_DIR, SURGE_Z_THRESHOLD
from cfpbkit.escalation_model import EscalationModelResult
from cfpbkit.nlp_surge import SurgeDetectionResult

# Mandatory guard against matplotlib LaTeX parsing errors on $ or special tokens
plt.rcParams["text.parse_math"] = False
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8


def generate_all_charts(
    scored_df: pd.DataFrame,
    surge_result: SurgeDetectionResult,
    model_result: EscalationModelResult,
    images_dir: Path = IMAGES_DIR,
) -> dict[str, str]:
    """Generate and save all pipeline visualization PNGs."""
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "weekly_volume_and_surge": str(_plot_weekly_volume_and_surge(scored_df, images_dir)),
        "ngram_velocity_heatmap": str(_plot_ngram_velocity_heatmap(surge_result, images_dir)),
        "dispute_escalation_roc_pr": str(_plot_dispute_escalation_performance(model_result, images_dir)),
    }
    return paths


def _plot_weekly_volume_and_surge(scored_df: pd.DataFrame, images_dir: Path) -> Path:
    out_path = images_dir / "weekly_volume_and_surge.png"

    weekly_prod = (
        scored_df.groupby(["cohort_week", "product"], as_index=False)
        .size()
        .pivot(index="cohort_week", columns="product", values="size")
        .fillna(0)
    )
    weekly_rates = (
        scored_df.groupby("cohort_week", as_index=False)
        .agg(
            dispute_rate=("is_disputed", lambda s: float(s.mean() * 100.0)),
            timely_rate=("is_timely", lambda s: float(s.mean() * 100.0)),
            total_complaints=("complaint_id", "count"),
        )
    )

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(13, 8.5),
        sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.16},
    )

    palette = {
        "Credit card": "#1D4ED8",
        "Checking or savings": "#0F766E",
        "Digital lending / BNPL": "#D97706",
        "UPI / Money transfer": "#7C3AED",
    }

    weeks = weekly_prod.index.to_numpy()
    bottom = np.zeros(len(weeks))
    for prod in ["Credit card", "Checking or savings", "Digital lending / BNPL", "UPI / Money transfer"]:
        if prod in weekly_prod.columns:
            vals = weekly_prod[prod].to_numpy()
            ax1.bar(
                weeks,
                vals,
                bottom=bottom,
                width=0.72,
                label=prod,
                color=palette[prod],
                alpha=0.88,
                edgecolor="white",
                linewidth=0.5,
            )
            bottom += vals

    # Highlight outage and surge windows cleanly
    ax1.axvspan(17.55, 23.45, color="#F59E0B", alpha=0.14, zorder=0)
    ax1.axvspan(20.55, 26.45, color="#DC2626", alpha=0.14, zorder=0)

    y_top = float(bottom.max()) * 1.26
    ax1.set_ylim(0, y_top)
    ax1.text(
        17.7,
        y_top * 0.93,
        "Wks 18-23: Delayed Refund SLA Outage",
        fontsize=9.2,
        fontweight="bold",
        color="#B45309",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF3C7", edgecolor="#F59E0B", alpha=0.95),
    )
    ax1.text(
        26.35,
        y_top * 0.82,
        "Wks 21-26: Double-Billing / Duplicate-Debit Surge",
        fontsize=9.2,
        fontweight="bold",
        color="#B91C1C",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEE2E2", edgecolor="#EF4444", alpha=0.95),
    )

    ax1.set_title(
        "CFPB Weekly Complaint Volume by Product & Injected Systemic Incident Windows (n = 50,000)",
        fontsize=13,
        fontweight="bold",
        pad=12,
        color="#0F172A",
    )
    ax1.set_ylabel("Weekly Complaints", fontsize=10.5, fontweight="bold", color="#334155")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=9.5)

    # Bottom panel: Dispute Rate vs Timely Response Rate
    ax2.axvspan(17.55, 23.45, color="#F59E0B", alpha=0.10, zorder=0)
    ax2.axvspan(20.55, 26.45, color="#DC2626", alpha=0.10, zorder=0)

    l1 = ax2.plot(
        weekly_rates["cohort_week"],
        weekly_rates["dispute_rate"],
        marker="o",
        linewidth=2.4,
        color="#DC2626",
        label="Consumer Dispute Rate (%)",
    )
    ax2.set_ylabel("Dispute Rate (%)", fontsize=10.5, fontweight="bold", color="#DC2626")
    ax2.tick_params(axis="y", labelcolor="#DC2626")
    ax2.set_ylim(0, max(55.0, float(weekly_rates["dispute_rate"].max()) * 1.2))
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(
        weekly_rates["cohort_week"],
        weekly_rates["timely_rate"],
        marker="s",
        linewidth=2.2,
        linestyle="--",
        color="#0F766E",
        label="Timely Response Rate (%)",
    )
    ax2_r.set_ylabel("Timely Response (%)", fontsize=10.5, fontweight="bold", color="#0F766E")
    ax2_r.tick_params(axis="y", labelcolor="#0F766E")
    ax2_r.set_ylim(50, 100)
    ax2_r.spines["top"].set_visible(False)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.5)
    ax2.set_xlabel("Cohort Week (Weeks 1-26, 2026)", fontsize=10.5, fontweight="bold", color="#334155")
    ax2.set_xticks(weeks)
    ax2.set_xlim(0.3, 26.7)

    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _plot_ngram_velocity_heatmap(surge_result: SurgeDetectionResult, images_dir: Path) -> Path:
    out_path = images_dir / "ngram_velocity_heatmap.png"

    top_surges = surge_result.surge_summary.head(12).copy()
    top_surges = top_surges.iloc[::-1].reset_index(drop=True)  # Reverse for top-down barh

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(17.0, 7.2),
        gridspec_kw={"width_ratios": [1.1, 1.2], "wspace": 0.56},
    )

    colors = ["#DC2626" if z >= 10 else "#EA580C" for z in top_surges["peak_z_score"]]
    bars = ax1.barh(top_surges["ngram"], top_surges["peak_z_score"], color=colors, alpha=0.9, height=0.68)
    ax1.axvline(
        SURGE_Z_THRESHOLD,
        color="#0F172A",
        linestyle="--",
        linewidth=1.5,
        label=f"Alert Threshold (Z = {SURGE_Z_THRESHOLD})",
    )

    x_max = float(top_surges["peak_z_score"].max()) * 1.48
    ax1.set_xlim(0, x_max)
    for bar, (_, row) in zip(bars, top_surges.iterrows()):
        wk_lbl = f"Wk {int(row['first_flag_week'])}" if pd.notna(row["first_flag_week"]) else "N/A"
        ax1.text(
            bar.get_width() + x_max * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"Z={row['peak_z_score']:.1f} (Flag: {wk_lbl})",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#1E293B",
        )

    ax1.set_title("Top Emerging 2/3-Gram Surge Alerts (Peak Velocity Z-Score)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Peak Weekly Velocity Z-Score vs Baseline (Wks 1-17)", fontsize=10, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=9)

    # Right panel: Heatmap of Z-scores across Weeks 15-26 for top 10 surge phrases
    heat_phrases = surge_result.surge_summary.head(10)["ngram"].tolist()
    heat_df = surge_result.weekly_z_scores[heat_phrases].T
    recent_cols = [c for c in heat_df.columns if int(c) >= 15]
    heat_df = heat_df[recent_cols]

    sns.heatmap(
        heat_df,
        ax=ax2,
        cmap="YlOrRd",
        vmin=0,
        vmax=min(40.0, float(heat_df.values.max())),
        annot=True,
        fmt=".1f",
        annot_kws={"size": 8},
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Weekly Z-Score", "shrink": 0.85},
    )
    ax2.set_title("Weekly Phrase Velocity Z-Score Trajectory (Weeks 15-26)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Cohort Week", fontsize=10, fontweight="bold")
    ax2.set_ylabel("")
    ax2.tick_params(axis="y", labelsize=9)
    ax2.tick_params(axis="x", labelsize=9)

    fig.suptitle(
        "Vectorized TF-IDF (2,3)-Gram Early Surge Detection (Z > 2.5)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
        color="#0F172A",
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _plot_dispute_escalation_performance(model_result: EscalationModelResult, images_dir: Path) -> Path:
    out_path = images_dir / "dispute_escalation_roc_pr.png"

    fpr, tpr = model_result.roc_data
    recall, precision = model_result.pr_data
    metrics = model_result.metrics
    kw_df = model_result.top_risk_keywords.head(12).iloc[::-1].reset_index(drop=True)

    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(16.5, 5.4),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.25], "wspace": 0.34},
    )

    # Panel 1: ROC Curve
    ax1.plot(fpr, tpr, color="#1D4ED8", linewidth=2.4, label=f"LogReg (ROC-AUC = {metrics['roc_auc']:.3f})")
    ax1.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.3, label="Random Baseline (0.500)")
    ax1.fill_between(fpr, tpr, alpha=0.10, color="#1D4ED8")
    ax1.set_title("ROC Curve (Out-of-Time Holdout)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("False Positive Rate", fontsize=10, fontweight="bold")
    ax1.set_ylabel("True Positive Rate", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=9)

    # Panel 2: Precision-Recall Curve
    base_rate = float(metrics["test_dispute_rate"])
    ax2.plot(
        recall,
        precision,
        color="#0F766E",
        linewidth=2.4,
        label=f"LogReg (PR-AUC = {metrics['pr_auc']:.3f})",
    )
    ax2.axhline(
        base_rate,
        color="#94A3B8",
        linestyle="--",
        linewidth=1.3,
        label=f"Base Dispute Rate ({base_rate:.3f})",
    )
    ax2.fill_between(recall, precision, alpha=0.10, color="#0F766E")
    ax2.set_title("Precision-Recall Curve", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Recall", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Precision", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 1.04)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", fontsize=9)

    # Panel 3: Top High-Risk Keywords
    bars = ax3.barh(kw_df["feature"], kw_df["coefficient"], color="#B91C1C", alpha=0.88, height=0.68)
    x_max = float(kw_df["coefficient"].max()) * 1.24
    ax3.set_xlim(0, x_max)
    for bar, coef in zip(bars, kw_df["coefficient"]):
        ax3.text(
            bar.get_width() + x_max * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"+{coef:.2f}",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#1E293B",
        )
    ax3.set_title("Top Dispute-Escalation Drivers (Log-Odds)", fontsize=11.5, fontweight="bold", pad=10)
    ax3.set_xlabel("Logistic Regression Coefficient", fontsize=10, fontweight="bold")
    ax3.grid(axis="x", linestyle="--", alpha=0.35)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    split_label = (
        "Train: Weeks 1-20 | Out-of-Time Holdout: Weeks 21-26"
        if "chronological" in str(metrics["split_mode"])
        else str(metrics["split_mode"]).replace("_", " ")
    )
    fig.suptitle(
        f"Dispute-Risk Escalation Classifier ({split_label})",
        fontsize=13,
        fontweight="bold",
        y=1.01,
        color="#0F172A",
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path
