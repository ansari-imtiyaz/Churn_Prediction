"""
run_pipeline.py
---------------
Master script — runs the full Telco Churn pipeline end to end:

  Step 1: Clean raw data + quality report
  Step 2: Exploratory data analysis + 7 figures
  Step 3: Train, tune & evaluate ML models + 5 figures + saved model
  Step 4: Generate self-contained HTML report

Usage:
    python run_pipeline.py

After running, open reports/Churn_Report.html in your browser.
To launch the interactive dashboard:
    streamlit run app.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd

from src.clean            import clean_raw_data
from src.analyse          import (
    load, fig_churn_distribution, fig_numeric_distributions,
    fig_boxplots, fig_categorical_vs_churn, fig_correlation_heatmap,
    fig_tenure_segments, fig_revenue_at_risk, generate_summary_table,
)
from src.train_model      import (
    preprocess, train_all, tune_best_model,
    plot_roc_curves, plot_confusion_matrix, plot_feature_importance,
    plot_model_comparison, plot_probability_distribution, save_model,
)
from src.report_generator import build_report

from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, classification_report
)

os.makedirs("data",    exist_ok=True)
os.makedirs("models",  exist_ok=True)
os.makedirs("reports", exist_ok=True)
os.makedirs("images",  exist_ok=True)


def main():
    print("=" * 60)
    print("  Telco Customer Churn — ML Pipeline")
    print("  IBM Telco Dataset · End-to-End")
    print("=" * 60)

    # ── Step 1: Data Cleaning ─────────────────────────────────
    print("\n[Step 1] Cleaning raw data...")
    df_clean, qc = clean_raw_data("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df_clean.to_csv("data/cleaned_churn_data.csv", index=False)
    qc.to_csv("reports/cleaning_quality_report.csv")
    print("\n  QC Report:")
    print(qc[["check","affected","action"]].to_string())

    # ── Step 2: EDA ───────────────────────────────────────────
    print("\n[Step 2] Exploratory data analysis...")
    df = load()
    fig_churn_distribution(df)
    fig_numeric_distributions(df)
    fig_boxplots(df)
    fig_categorical_vs_churn(df)
    fig_correlation_heatmap(df)
    fig_tenure_segments(df)
    fig_revenue_at_risk(df)
    summary = generate_summary_table(df)
    print("\n  Summary Statistics:")
    print(summary.to_string(index=False))

    # ── Step 3: Model Training ────────────────────────────────
    print("\n[Step 3] Preprocessing & training models...")
    X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, features, scaler = preprocess()

    results = train_all(X_train, X_test, y_train, y_test, X_train_sc, X_test_sc)

    print("\n  Hyperparameter tuning (GridSearchCV)...")
    best_model, best_params = tune_best_model(X_train, y_train)
    y_pred_best = best_model.predict(X_test)
    y_prob_best = best_model.predict_proba(X_test)[:, 1]
    best_result = {
        "Model":    "RF Tuned (Final)",
        "Accuracy": round(accuracy_score(y_test, y_pred_best), 4),
        "ROC-AUC":  round(roc_auc_score(y_test, y_prob_best), 4),
        "F1-Score": round(f1_score(y_test, y_pred_best), 4),
        "model":    best_model,
        "y_pred":   y_pred_best,
        "y_prob":   y_prob_best,
        "needs_scaling": False,
    }
    results.append(best_result)

    print("\n  Generating model figures...")
    comp_df = plot_model_comparison(results)
    plot_roc_curves(results, y_test)
    plot_confusion_matrix(best_result, y_test)
    feat_df = plot_feature_importance(best_model, features)
    plot_probability_distribution(best_result, y_test)

    print("\n  Classification Report (Final Model):")
    print(classification_report(y_test, y_pred_best, target_names=["Retained", "Churned"]))

    print("\n  Model Comparison:")
    print(comp_df[["Model","Accuracy","ROC-AUC","F1-Score"]].to_string(index=False))

    print("\n  Saving model...")
    save_model(best_model, features)
    pd.DataFrame([best_params]).to_csv("reports/best_hyperparams.csv", index=False)

    # ── Step 4: HTML Report ───────────────────────────────────
    print("\n[Step 4] Generating HTML report...")
    build_report()

    # ── Summary ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Pipeline complete. All outputs:")
    for folder in ["data", "models", "reports"]:
        for f in sorted(os.listdir(folder)):
            size = os.path.getsize(f"{folder}/{f}")
            print(f"    {folder}/{f:<50} {size//1024:>4} KB")
    print("=" * 60)
    print("\n  ➜  Open reports/Churn_Report.html in your browser.")
    print("  ➜  Run: streamlit run app.py  for the live dashboard.")


if __name__ == "__main__":
    main()
