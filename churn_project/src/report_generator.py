"""
report_generator.py
-------------------
Step 4: Generate a self-contained HTML report embedding all figures and tables.
"""

import pandas as pd
import base64
import os
from datetime import datetime

FIGURES = [
    ("reports/fig1_churn_distribution.png",      "Figure 1 — Churn Distribution"),
    ("reports/fig2_numeric_distributions.png",   "Figure 2 — Numeric Feature Distributions"),
    ("reports/fig3_boxplots.png",                "Figure 3 — Key Metrics: Churned vs Retained"),
    ("reports/fig4_categorical_vs_churn.png",    "Figure 4 — Categorical Features vs Churn"),
    ("reports/fig5_correlation_heatmap.png",     "Figure 5 — Correlation Heatmap"),
    ("reports/fig6_tenure_segments.png",         "Figure 6 — Tenure Segmentation"),
    ("reports/fig7_revenue_at_risk.png",         "Figure 7 — Revenue at Risk"),
    ("reports/fig8_roc_curves.png",              "Figure 8 — ROC Curves (All Models)"),
    ("reports/fig9_confusion_matrix.png",        "Figure 9 — Confusion Matrix"),
    ("reports/fig10_feature_importance.png",     "Figure 10 — Feature Importance"),
    ("reports/fig11_model_comparison.png",       "Figure 11 — Model Comparison"),
    ("reports/fig12_probability_threshold.png",  "Figure 12 — Threshold Optimisation"),
]

TABLES = [
    ("reports/cleaning_quality_report.csv", "Table 1 — Data Cleaning Quality Report"),
    ("reports/summary_statistics.csv",      "Table 2 — Summary Statistics by Churn"),
    ("reports/model_comparison.csv",        "Table 3 — Model Performance Comparison"),
    ("reports/feature_importance.csv",      "Table 4 — Feature Importance (Top 15)"),
    ("reports/revenue_at_risk.csv",         "Table 5 — Revenue at Risk"),
    ("reports/churn_by_tenure_segment.csv", "Table 6 — Churn Rate by Tenure Segment"),
    ("reports/best_hyperparams.csv",        "Table 7 — Best Hyperparameters"),
]

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Arial,sans-serif;background:#f4f7fb;color:#222}
header{background:#1B3A6B;color:white;padding:2rem 3rem}
header h1{font-size:2rem;font-weight:700}
header p{font-size:1rem;color:#BDD4F0;margin-top:.4rem}
nav{background:#2E75B6;padding:.6rem 3rem;display:flex;gap:1.5rem;flex-wrap:wrap}
nav a{color:#EBF2FA;text-decoration:none;font-size:.9rem;font-weight:500}
nav a:hover{text-decoration:underline}
main{max-width:1200px;margin:0 auto;padding:2rem}
section{margin-bottom:3rem}
h2{color:#1B3A6B;font-size:1.25rem;border-bottom:3px solid #2E75B6;padding-bottom:.4rem;margin-bottom:1.2rem}
.card{background:white;border-radius:8px;box-shadow:0 2px 8px #0001;padding:1.5rem;margin-bottom:1.5rem}
.card h3{color:#2E75B6;font-size:1rem;margin-bottom:1rem}
.card img{width:100%;border-radius:4px}
.stats-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:2rem}
.stat-card{background:white;border-radius:8px;box-shadow:0 2px 8px #0001;padding:1.2rem;text-align:center;border-top:4px solid #2E75B6}
.stat-card .num{font-size:2rem;font-weight:700;color:#1B3A6B}
.stat-card .lbl{font-size:.85rem;color:#666;margin-top:.3rem}
.stat-card.red{border-top-color:#C00000}.stat-card.red .num{color:#C00000}
.stat-card.green{border-top-color:#70AD47}.stat-card.green .num{color:#70AD47}
table{width:100%;border-collapse:collapse;font-size:.88rem}
thead tr{background:#1B3A6B;color:white}
th,td{padding:.55rem .8rem;text-align:left;border-bottom:1px solid #e2e8f0}
tbody tr:nth-child(even){background:#EBF2FA}
tbody tr:hover{background:#d0e4f7}
footer{background:#1B3A6B;color:#BDD4F0;text-align:center;padding:1.2rem;font-size:.85rem}
@media(max-width:768px){.stats-grid{grid-template-columns:1fr}}
"""


def img_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def df_to_html(df):
    headers = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = ""
    for _, row in df.iterrows():
        rows += "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>"
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table>"


def build_report():
    try:
        df = pd.read_csv("data/cleaned_churn_data.csv")
        n_total   = len(df)
        n_churned = (df["Churn"] == "Yes").sum()
        churn_rate = n_churned / n_total
        rev_risk   = df.loc[df["Churn"] == "Yes", "MonthlyCharges"].sum() * 12
    except Exception:
        n_total = n_churned = churn_rate = rev_risk = "N/A"

    try:
        comp = pd.read_csv("reports/model_comparison.csv")
        best_auc = comp["ROC-AUC"].max()
    except Exception:
        best_auc = "N/A"

    figs_html = ""
    for path, caption in FIGURES:
        if os.path.exists(path):
            b64 = img_b64(path)
            figs_html += f"""
            <div class="card">
              <h3>{caption}</h3>
              <img src="data:image/png;base64,{b64}" alt="{caption}"/>
            </div>"""

    tables_html = ""
    for path, caption in TABLES:
        if os.path.exists(path):
            try:
                dfx = pd.read_csv(path)
                tables_html += f"""
                <div class="card">
                  <h3>{caption}</h3>
                  {df_to_html(dfx)}
                </div>"""
            except Exception:
                pass

    now = datetime.now().strftime("%d %B %Y, %H:%M")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Telco Customer Churn — Analysis Report</title>
<style>{CSS}</style>
</head>
<body>
<header>
  <h1>Telco Customer Churn — Full Pipeline Report</h1>
  <p>End-to-end ML project: EDA · Feature Engineering · Model Training · Business Impact · Generated {now}</p>
</header>
<nav>
  <a href="#overview">Overview</a>
  <a href="#figures">Figures</a>
  <a href="#tables">Tables</a>
</nav>
<main>
  <section id="overview">
    <h2>Project Overview</h2>
    <div class="stats-grid">
      <div class="stat-card">
        <div class="num">{n_total:,}</div>
        <div class="lbl">Total Customers</div>
      </div>
      <div class="stat-card red">
        <div class="num">{n_churned:,}</div>
        <div class="lbl">Churned Customers</div>
      </div>
      <div class="stat-card red">
        <div class="num">{churn_rate:.1%}</div>
        <div class="lbl">Churn Rate</div>
      </div>
      <div class="stat-card green">
        <div class="num">{best_auc:.3f}</div>
        <div class="lbl">Best Model AUC</div>
      </div>
    </div>
    <div class="card">
      <h3>About This Project</h3>
      <p style="line-height:1.7;color:#444">
        This end-to-end pipeline analyses the <strong>IBM Telco Customer Churn</strong> dataset.
        Starting from raw data, it performs cleaning and quality validation, exploratory data analysis
        with 7 business-focused visualisations, and a full ML pipeline including Logistic Regression,
        Random Forest, Gradient Boosting, and hyperparameter-tuned Random Forest via GridSearchCV.
        Business impact (revenue at risk, retention ROI) is quantified. A Streamlit dashboard allows
        real-time individual customer churn scoring.
      </p>
      <p style="margin-top:1rem;line-height:1.7;color:#444">
        <strong>Tools:</strong> Python · pandas · scikit-learn · matplotlib · seaborn · Streamlit · joblib
      </p>
    </div>
  </section>
  <section id="figures">
    <h2>Analysis Figures</h2>
    {figs_html}
  </section>
  <section id="tables">
    <h2>Data Tables</h2>
    {tables_html}
  </section>
</main>
<footer>
  Telco Churn Pipeline · Imtiyaz Ansari · University of Hamburg · imtiyazansari.d08@gmail.com
</footer>
</body>
</html>"""

    out = "reports/Churn_Report.html"
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  ✓ Churn_Report.html  ({os.path.getsize(out)//1024} KB)")


if __name__ == "__main__":
    print("\n── Generating HTML report ────────────────────────────────")
    build_report()
