"""
train_model.py
--------------
Step 3: Preprocess, train, evaluate, tune and save the churn prediction model.

Models:
  1. Logistic Regression (baseline)
  2. Random Forest (default)
  3. Random Forest (balanced, tuned) ← final saved model

Outputs:
  - models/churn_model.pkl
  - models/model_features.pkl
  - reports/model_comparison.csv
  - reports/fig_model_*.png  (ROC, confusion matrix, feature importance)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
import os

from sklearn.model_selection  import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing    import StandardScaler
from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble         import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics          import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    f1_score
)
import warnings
warnings.filterwarnings("ignore")

os.makedirs("models",  exist_ok=True)
os.makedirs("reports", exist_ok=True)

BLUE  = "#2E75B6"
RED   = "#C00000"
GREEN = "#70AD47"
NAVY  = "#1B3A6B"

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "figure.dpi":        130,
})


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess(path: str = "data/cleaned_churn_data.csv"):
    df = pd.read_csv(path)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    cat_cols = X.select_dtypes(include="object").columns
    X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    print(f"  Features after encoding: {X_encoded.shape[1]}")
    print(f"  Churn rate: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, X_encoded.columns, scaler


# ── Model training ────────────────────────────────────────────────────────────

def train_all(X_train, X_test, y_train, y_test, X_train_sc, X_test_sc):
    results = []

    # 1. Logistic Regression
    print("  Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    lr.fit(X_train_sc, y_train)
    y_pred_lr = lr.predict(X_test_sc)
    y_prob_lr = lr.predict_proba(X_test_sc)[:, 1]
    results.append({
        "Model":    "Logistic Regression",
        "Accuracy": round(accuracy_score(y_test, y_pred_lr), 4),
        "ROC-AUC":  round(roc_auc_score(y_test, y_prob_lr), 4),
        "F1-Score": round(f1_score(y_test, y_pred_lr), 4),
        "model":    lr, "y_pred": y_pred_lr, "y_prob": y_prob_lr,
        "needs_scaling": True,
    })

    # 2. Random Forest (default)
    print("  Training Random Forest (default)...")
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    y_prob_rf = rf.predict_proba(X_test)[:, 1]
    results.append({
        "Model":    "Random Forest",
        "Accuracy": round(accuracy_score(y_test, y_pred_rf), 4),
        "ROC-AUC":  round(roc_auc_score(y_test, y_prob_rf), 4),
        "F1-Score": round(f1_score(y_test, y_pred_rf), 4),
        "model":    rf, "y_pred": y_pred_rf, "y_prob": y_prob_rf,
        "needs_scaling": False,
    })

    # 3. Random Forest (balanced)
    print("  Training Random Forest (balanced)...")
    rf_bal = RandomForestClassifier(
        n_estimators=300, random_state=42,
        class_weight="balanced", max_depth=10, min_samples_split=10, n_jobs=-1
    )
    rf_bal.fit(X_train, y_train)
    y_pred_bal = rf_bal.predict(X_test)
    y_prob_bal = rf_bal.predict_proba(X_test)[:, 1]
    results.append({
        "Model":    "RF Balanced",
        "Accuracy": round(accuracy_score(y_test, y_pred_bal), 4),
        "ROC-AUC":  round(roc_auc_score(y_test, y_prob_bal), 4),
        "F1-Score": round(f1_score(y_test, y_pred_bal), 4),
        "model":    rf_bal, "y_pred": y_pred_bal, "y_prob": y_prob_bal,
        "needs_scaling": False,
    })

    # 4. Gradient Boosting
    print("  Training Gradient Boosting...")
    gb = GradientBoostingClassifier(n_estimators=200, random_state=42, max_depth=4, learning_rate=0.1)
    gb.fit(X_train, y_train)
    y_pred_gb = gb.predict(X_test)
    y_prob_gb = gb.predict_proba(X_test)[:, 1]
    results.append({
        "Model":    "Gradient Boosting",
        "Accuracy": round(accuracy_score(y_test, y_pred_gb), 4),
        "ROC-AUC":  round(roc_auc_score(y_test, y_prob_gb), 4),
        "F1-Score": round(f1_score(y_test, y_pred_gb), 4),
        "model":    gb, "y_pred": y_pred_gb, "y_prob": y_prob_gb,
        "needs_scaling": False,
    })

    return results


# ── Hyperparameter tuning ─────────────────────────────────────────────────────

def tune_best_model(X_train, y_train):
    print("  Running GridSearchCV (this may take a few minutes)...")
    param_grid = {
        "n_estimators":    [100, 200, 300],
        "max_depth":       [5, 10, 15],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf":  [1, 2, 4],
    }
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1),
        param_grid, cv=StratifiedKFold(3), scoring="roc_auc", n_jobs=-1, verbose=0
    )
    grid.fit(X_train, y_train)
    print(f"  Best params: {grid.best_params_}")
    print(f"  Best CV AUC: {grid.best_score_:.4f}")
    return grid.best_estimator_, grid.best_params_


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_roc_curves(results, y_test):
    ORANGE = "#ED7D31"; PURPLE = "#7030A0"
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [BLUE, GREEN, ORANGE, PURPLE, RED]
    for res, color in zip(results, colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        ax.plot(fpr, tpr, label=f"{res['Model']} (AUC={res['ROC-AUC']:.3f})",
                linewidth=2, color=color)
    ax.plot([0,1],[0,1], "k--", linewidth=1, alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models", fontweight="bold", fontsize=12)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig("reports/fig8_roc_curves.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig8_roc_curves.png")


def plot_confusion_matrix(best_model_result, y_test):
    cm = confusion_matrix(y_test, best_model_result["y_pred"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=["Retained", "Churned"],
                yticklabels=["Retained", "Churned"],
                linewidths=1, linecolor="white")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    axes[0].set_title(f"Confusion Matrix — {best_model_result['Model']}", fontweight="bold")

    cm_norm = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Blues", ax=axes[1],
                xticklabels=["Retained", "Churned"],
                yticklabels=["Retained", "Churned"],
                linewidths=1, linecolor="white")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title("Normalised Confusion Matrix", fontweight="bold")

    plt.tight_layout()
    plt.savefig("reports/fig9_confusion_matrix.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig9_confusion_matrix.png")


def plot_feature_importance(best_model, features, top_n=15):
    importances = best_model.feature_importances_
    feat_df = pd.DataFrame({"Feature": features, "Importance": importances})
    feat_df = feat_df.sort_values("Importance", ascending=False).head(top_n)
    feat_df.to_csv("reports/feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = [RED if i < 5 else BLUE if i < 10 else "#4BACC6"
              for i in range(len(feat_df))]
    bars = ax.barh(feat_df["Feature"][::-1], feat_df["Importance"][::-1],
                   color=colors[::-1], alpha=0.88)
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top {top_n} Churn Drivers — Random Forest", fontweight="bold", fontsize=12)
    for bar, val in zip(bars, feat_df["Importance"][::-1]):
        ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig("reports/fig10_feature_importance.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig10_feature_importance.png")
    return feat_df


def plot_model_comparison(results):
    comp_df = pd.DataFrame([{k: v for k, v in r.items()
                              if k in ["Model","Accuracy","ROC-AUC","F1-Score"]}
                             for r in results])
    comp_df.to_csv("reports/model_comparison.csv", index=False)

    ORANGE = "#ED7D31"
    PURPLE = "#7030A0"
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    metrics = ["Accuracy", "ROC-AUC", "F1-Score"]
    colors = [BLUE, GREEN, ORANGE, RED, PURPLE][:len(results)]

    for ax, metric in zip(axes, metrics):
        bars = ax.bar(comp_df["Model"], comp_df[metric], color=colors, alpha=0.88)
        ax.set_ylim(0.5, 1.0)
        ax.set_ylabel(metric)
        ax.set_title(metric, fontweight="bold")
        ax.set_xticklabels(comp_df["Model"], rotation=20, ha="right", fontsize=8)
        for bar, val in zip(bars, comp_df[metric]):
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.003,
                    f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")

    fig.suptitle("Model Comparison — Performance Metrics", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/fig11_model_comparison.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig11_model_comparison.png")
    return comp_df


def plot_probability_distribution(best_model_result, y_test):
    probs = best_model_result["y_prob"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for churn_val, label, color in [(0, "Retained", BLUE), (1, "Churned", RED)]:
        mask = y_test == churn_val
        axes[0].hist(probs[mask], bins=30, alpha=0.6, label=label, color=color, edgecolor="white")
    axes[0].axvline(0.5, color="black", linestyle="--", linewidth=1.5, label="Threshold 0.5")
    axes[0].set_xlabel("Predicted Churn Probability")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Predicted Probability Distribution", fontweight="bold")
    axes[0].legend()

    thresholds = np.arange(0.1, 0.9, 0.05)
    f1s = [f1_score(y_test, (probs >= t).astype(int)) for t in thresholds]
    best_thresh = thresholds[np.argmax(f1s)]
    axes[1].plot(thresholds, f1s, color=BLUE, linewidth=2, marker="o", markersize=4)
    axes[1].axvline(best_thresh, color=RED, linestyle="--", linewidth=1.5,
                    label=f"Best threshold = {best_thresh:.2f} (F1={max(f1s):.3f})")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("F1 Score")
    axes[1].set_title("F1 Score vs Decision Threshold", fontweight="bold")
    axes[1].legend(fontsize=9)

    fig.suptitle("Prediction Analysis — Probability & Threshold Optimisation",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/fig12_probability_threshold.png", bbox_inches="tight")
    plt.close()
    print("  ✓ fig12_probability_threshold.png")


# ── Save model ────────────────────────────────────────────────────────────────

def save_model(model, features):
    joblib.dump(model,    "models/churn_model.pkl")
    joblib.dump(list(features), "models/model_features.pkl")
    print("  ✓ models/churn_model.pkl")
    print("  ✓ models/model_features.pkl")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n── Preprocessing ─────────────────────────────────────────")
    X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, features, scaler = preprocess()

    print("\n── Training models ───────────────────────────────────────")
    results = train_all(X_train, X_test, y_train, y_test, X_train_sc, X_test_sc)

    print("\n── Hyperparameter tuning ─────────────────────────────────")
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

    print("\n── Generating plots ──────────────────────────────────────")
    comp_df = plot_model_comparison(results)
    plot_roc_curves(results, y_test)
    plot_confusion_matrix(best_result, y_test)
    feat_df = plot_feature_importance(best_model, features)
    plot_probability_distribution(best_result, y_test)

    print("\n── Classification Report (Final Model) ───────────────────")
    print(classification_report(y_test, y_pred_best, target_names=["Retained", "Churned"]))

    print("\n── Model Comparison ──────────────────────────────────────")
    print(comp_df[["Model","Accuracy","ROC-AUC","F1-Score"]].to_string(index=False))

    print("\n── Saving model ──────────────────────────────────────────")
    save_model(best_model, features)

    pd.DataFrame([best_params]).to_csv("reports/best_hyperparams.csv", index=False)
    print("\n  Top 10 churn drivers:")
    print(feat_df.head(10).to_string(index=False))
