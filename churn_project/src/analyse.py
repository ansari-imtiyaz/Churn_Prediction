"""
analyse.py
----------
Step 2: Full exploratory data analysis of the cleaned Telco churn dataset.

Produces 8 publication-ready figures + summary CSV tables saved to reports/.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

os.makedirs("reports", exist_ok=True)
os.makedirs("images",  exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────────
BLUE    = "#2E75B6"
RED     = "#C00000"
GREEN   = "#70AD47"
ORANGE  = "#ED7D31"
PURPLE  = "#7030A0"
NAVY    = "#1B3A6B"
COLORS  = [BLUE, RED, GREEN, ORANGE, PURPLE, "#4BACC6", "#FFC000"]

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "figure.dpi":        130,
})

CHURN_COLORS = {"No": BLUE, "Yes": RED}


def load(path="data/cleaned_churn_data.csv"):
    df = pd.read_csv(path)
    return df


# ── Fig 1: Churn distribution ─────────────────────────────────────────────────
def fig_churn_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    counts = df["Churn"].value_counts()
    colors = [CHURN_COLORS.get(l, BLUE) for l in counts.index]
    axes[0].bar(counts.index, counts.values, color=colors, width=0.5, alpha=0.88)
    for i, (label, val) in enumerate(zip(counts.index, counts.values)):
        axes[0].text(i, val + 30, str(val), ha="center", fontweight="bold")
    axes[0].set_title("Churn Count", fontweight="bold")
    axes[0].set_ylabel("Number of Customers")

    pcts = df["Churn"].value_counts(normalize=True) * 100
    wedges, texts, autotexts = axes[1].pie(
        pcts.values, labels=pcts.index, colors=colors,
        autopct="%1.1f%%", startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2}
    )
    for at in autotexts:
        at.set_fontweight("bold")
    axes[1].set_title("Churn Rate", fontweight="bold")

    fig.suptitle("Customer Churn Distribution\n~27% of customers churned — a significant retention challenge",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/fig1_churn_distribution.png", bbox_inches="tight")
    plt.savefig("images/churn_distribution.png",       bbox_inches="tight")
    plt.close()
    print("  ✓ fig1_churn_distribution.png")


# ── Fig 2: Tenure, MonthlyCharges, TotalCharges ───────────────────────────────
def fig_numeric_distributions(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    num_cols = [("tenure", "Tenure (Months)", BLUE),
                ("MonthlyCharges", "Monthly Charges ($)", ORANGE),
                ("TotalCharges",   "Total Charges ($)",   GREEN)]

    for ax, (col, label, color) in zip(axes, num_cols):
        for churn_val, lc in [("No", BLUE), ("Yes", RED)]:
            subset = df.loc[df["Churn"] == churn_val, col]
            ax.hist(subset, bins=30, alpha=0.6, label=f"Churn={churn_val}", color=lc, edgecolor="white")
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
        ax.set_title(label, fontweight="bold")
        ax.legend(fontsize=8)

    fig.suptitle("Numeric Feature Distributions — Churned vs Retained", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/fig2_numeric_distributions.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig2_numeric_distributions.png")


# ── Fig 3: Boxplots ───────────────────────────────────────────────────────────
def fig_boxplots(df):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, col, label in zip(axes,
        ["tenure", "MonthlyCharges", "TotalCharges"],
        ["Tenure (Months)", "Monthly Charges ($)", "Total Charges ($)"]):
        data_no  = df.loc[df["Churn"] == "No",  col]
        data_yes = df.loc[df["Churn"] == "Yes", col]
        bp = ax.boxplot([data_no, data_yes], patch_artist=True,
                        labels=["Retained", "Churned"],
                        medianprops={"color": "white", "linewidth": 2.5})
        bp["boxes"][0].set_facecolor(BLUE)
        bp["boxes"][1].set_facecolor(RED)
        bp["boxes"][0].set_alpha(0.8)
        bp["boxes"][1].set_alpha(0.8)
        ax.set_ylabel(label)
        ax.set_title(label, fontweight="bold")

    fig.suptitle("Key Metrics — Churned vs Retained Customers", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/fig3_boxplots.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig3_boxplots.png")


# ── Fig 4: Categorical features vs churn ─────────────────────────────────────
def fig_categorical_vs_churn(df):
    cat_cols = ["Contract", "PaymentMethod", "InternetService",
                "gender", "SeniorCitizen", "Partner"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    for ax, col in zip(axes.flat, cat_cols):
        ct = df.groupby([col, "Churn"]).size().unstack(fill_value=0)
        ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
        x = np.arange(len(ct_pct))
        width = 0.35
        bars_no  = ax.bar(x - width/2, ct_pct.get("No",  0), width, label="No",  color=BLUE, alpha=0.85)
        bars_yes = ax.bar(x + width/2, ct_pct.get("Yes", 0), width, label="Yes", color=RED,  alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(ct_pct.index, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("% of group")
        ax.set_ylim(0, 115)
        ax.set_title(col, fontweight="bold")
        ax.legend(title="Churn", fontsize=7)
        for bar in bars_yes:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1, f"{h:.0f}%",
                    ha="center", va="bottom", fontsize=7, color=RED)

    fig.suptitle("Churn Rate by Category — Key Business Drivers", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/fig4_categorical_vs_churn.png", bbox_inches="tight")
    plt.savefig("images/contract_vs_churn.png",          bbox_inches="tight")
    plt.close()
    print("  ✓ fig4_categorical_vs_churn.png")


# ── Fig 5: Correlation heatmap ────────────────────────────────────────────────
def fig_correlation_heatmap(df):
    df2 = df.copy()
    df2["ChurnNumeric"] = df2["Churn"].map({"Yes": 1, "No": 0})
    numeric_df = df2.select_dtypes(include=np.number)
    corr = numeric_df.corr()
    corr.to_csv("reports/correlation_matrix.csv")

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                mask=mask, ax=ax, linewidths=0.5,
                annot_kws={"size": 9})
    ax.set_title("Spearman Correlation Heatmap — Numeric Features", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig("reports/fig5_correlation_heatmap.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig5_correlation_heatmap.png")


# ── Fig 6: Tenure segments ────────────────────────────────────────────────────
def fig_tenure_segments(df):
    df2 = df.copy()
    df2["tenure_segment"] = pd.cut(df2["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=["0–12 mo (New)", "13–24 mo", "25–48 mo", "49–72 mo (Loyal)"])

    seg_churn = df2.groupby("tenure_segment", observed=True)["Churn"].apply(
        lambda x: (x == "Yes").mean() * 100).reset_index()
    seg_churn.columns = ["Segment", "Churn Rate (%)"]
    seg_churn.to_csv("reports/churn_by_tenure_segment.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    bar_colors = [RED if v > 25 else ORANGE if v > 15 else GREEN for v in seg_churn["Churn Rate (%)"]]
    axes[0].bar(seg_churn["Segment"], seg_churn["Churn Rate (%)"], color=bar_colors, alpha=0.88)
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_title("Churn Rate by Tenure Segment", fontweight="bold")
    for i, row in seg_churn.iterrows():
        axes[0].text(i, row["Churn Rate (%)"] + 0.5, f"{row['Churn Rate (%)']:.1f}%",
                     ha="center", fontweight="bold", fontsize=9)
    axes[0].set_xticklabels(seg_churn["Segment"], rotation=15, ha="right", fontsize=9)

    counts = df2.groupby("tenure_segment", observed=True)["Churn"].value_counts().unstack(fill_value=0)
    x = np.arange(len(counts))
    axes[1].bar(x - 0.2, counts.get("No",  0), width=0.4, label="Retained", color=BLUE, alpha=0.85)
    axes[1].bar(x + 0.2, counts.get("Yes", 0), width=0.4, label="Churned",  color=RED,  alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(counts.index, rotation=15, ha="right", fontsize=9)
    axes[1].set_ylabel("Count")
    axes[1].set_title("Customer Volume by Tenure Segment", fontweight="bold")
    axes[1].legend()

    fig.suptitle("Tenure Segmentation Analysis — New Customers at Highest Risk",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/fig6_tenure_segments.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig6_tenure_segments.png")


# ── Fig 7: Revenue at risk ────────────────────────────────────────────────────
def fig_revenue_at_risk(df):
    churned = df[df["Churn"] == "Yes"]
    retained = df[df["Churn"] == "No"]

    monthly_at_risk = churned["MonthlyCharges"].sum()
    annual_at_risk  = monthly_at_risk * 12
    avg_monthly_churned  = churned["MonthlyCharges"].mean()
    avg_monthly_retained = retained["MonthlyCharges"].mean()

    summary = pd.DataFrame([{
        "Churned customers":           len(churned),
        "Retained customers":          len(retained),
        "Monthly revenue at risk ($)": round(monthly_at_risk, 2),
        "Annual revenue at risk ($)":  round(annual_at_risk, 2),
        "Avg monthly charge - churned":    round(avg_monthly_churned, 2),
        "Avg monthly charge - retained":   round(avg_monthly_retained, 2),
    }]).T.reset_index()
    summary.columns = ["Metric", "Value"]
    summary.to_csv("reports/revenue_at_risk.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    cats = ["Retained", "Churned"]
    vals = [retained["MonthlyCharges"].sum(), monthly_at_risk]
    colors = [BLUE, RED]
    bars = axes[0].bar(cats, vals, color=colors, width=0.5, alpha=0.88)
    for bar, val in zip(bars, vals):
        axes[0].text(bar.get_x() + bar.get_width()/2, val + 500,
                     f"${val:,.0f}", ha="center", fontweight="bold")
    axes[0].set_ylabel("Total Monthly Revenue ($)")
    axes[0].set_title("Monthly Revenue: Retained vs At-Risk", fontweight="bold")

    contract_revenue = df.groupby(["Contract", "Churn"])["MonthlyCharges"].sum().unstack(fill_value=0)
    x = np.arange(len(contract_revenue))
    axes[1].bar(x - 0.2, contract_revenue.get("No",  0), 0.4, label="Retained", color=BLUE, alpha=0.85)
    axes[1].bar(x + 0.2, contract_revenue.get("Yes", 0), 0.4, label="At Risk",  color=RED,  alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(contract_revenue.index, fontsize=10)
    axes[1].set_ylabel("Monthly Revenue ($)")
    axes[1].set_title("Revenue at Risk by Contract Type", fontweight="bold")
    axes[1].legend()

    fig.suptitle(f"Business Impact — ${annual_at_risk:,.0f} Annual Revenue at Risk",
                 fontsize=13, fontweight="bold", color=RED)
    plt.tight_layout()
    plt.savefig("reports/fig7_revenue_at_risk.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig7_revenue_at_risk.png")


# ── Fig 8: Summary statistics table ──────────────────────────────────────────
def generate_summary_table(df):
    summary = df.groupby("Churn").agg(
        Count=("customerID", "count"),
        Pct_Senior=("SeniorCitizen", lambda x: round(x.mean() * 100, 1)),
        Avg_Tenure=("tenure", lambda x: round(x.mean(), 1)),
        Avg_MonthlyCharges=("MonthlyCharges", lambda x: round(x.mean(), 2)),
        Avg_TotalCharges=("TotalCharges", lambda x: round(x.mean(), 2)),
        Pct_Partner=("Partner", lambda x: round((x == "Yes").mean() * 100, 1)),
    ).reset_index()
    summary.to_csv("reports/summary_statistics.csv", index=False)
    print("  ✓ summary_statistics.csv")
    return summary


if __name__ == "__main__":
    df = load()
    print(f"\n── EDA: {len(df)} customers, {df.columns.tolist()} ──")
    print("\n── Generating analysis figures ───────────────────────────")
    fig_churn_distribution(df)
    fig_numeric_distributions(df)
    fig_boxplots(df)
    fig_categorical_vs_churn(df)
    fig_correlation_heatmap(df)
    fig_tenure_segments(df)
    fig_revenue_at_risk(df)
    summary = generate_summary_table(df)
    print("\n  Summary:")
    print(summary.to_string(index=False))
    print("\nAll EDA outputs saved to reports/ and images/")
