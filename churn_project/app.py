"""
app.py - Customer Churn Prediction Dashboard
---------------------------------------------
Streamlit app with:
  - Customer-level churn prediction
  - Segment analysis tab
  - Business impact tab
  - Feature importance explanation

Run:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

# Page config
st.set_page_config(
    page_title="Churn Prediction Dashboard",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
html, body, .stApp, [data-testid="stAppViewContainer"],
[data-testid="stMain"], [data-testid="stHeader"] {
    background: #FFF8F4 !important;
    color: #555477 !important;
}
[data-testid="stAppViewContainer"] * {
    color: #555477 !important;
}
[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {
    background: #F1E7E2 !important;
}
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"],
[data-testid="stMetricLabel"], [data-testid="stMetricValue"],
label, p, span, h1, h2, h3, h4, [data-testid="stCaptionContainer"] {
    color: #555477 !important;
}
[data-baseweb="select"], [data-baseweb="select"] > div,
[data-baseweb="select"] [role="combobox"],
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div {
    background: #FFFDFE !important;
    border-color: #D8D2E8 !important;
    color: #555477 !important;
}
[data-baseweb="popover"], [data-baseweb="menu"],
[data-baseweb="popover"] ul, [data-baseweb="menu"] ul,
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="menu"] [role="listbox"] {
    background: #F4F1FB !important;
    border-color: #D8D2E8 !important;
}
[data-baseweb="popover"] li, [data-baseweb="menu"] li,
[data-baseweb="menu-item"], [role="listbox"] [role="option"],
[role="listbox"], [role="option"] {
    background: #F4F1FB !important;
    color: #555477 !important;
}
[data-baseweb="menu-item"]:hover, [role="option"]:hover,
[role="option"][aria-selected="true"], [role="option"][aria-focused="true"] {
    background: #E3DEF8 !important;
    color: #514D83 !important;
}
button[kind="primary"], button[kind="secondary"] {
    background: #DED9FA !important;
    border: 1px solid #AAA1E2 !important;
    color: #514D83 !important;
    font-weight: 700 !important;
}
button[kind="primary"]:hover, button[kind="secondary"]:hover {
    background: #CEC7F4 !important;
    border-color: #9389D3 !important;
    color: #494575 !important;
}
button[kind="primary"]:focus, button[kind="secondary"]:focus {
    box-shadow: 0 0 0 3px #C9C1F0 !important;
}
[data-testid="stAlert"] {
    background: #F4EFFB !important;
    border-color: #D8CEEF !important;
}
[data-testid="stMetric"], [data-testid="stDataFrame"] {
    background: #FFFDFC !important;
    border-color: #E8DFF0 !important;
}
[data-testid="stProgress"] > div > div {
    background: #B7AEEB !important;
}
.metric-card {
    background: #F4EFFB; border-left: 5px solid #B7AEEB;
    padding: 1rem; border-radius: 6px; margin-bottom: 1rem;
}
p.risk-high   { color: #A96875 !important; font-weight: 700; font-size: 1.3rem; }
p.risk-medium { color: #A47C4F !important; font-weight: 700; font-size: 1.3rem; }
p.risk-low    { color: #548776 !important; font-weight: 700; font-size: 1.3rem; }
.status-message {
    background: #F2F0FB; border-radius: 6px; padding: 0.75rem 1rem;
    color: #555477 !important;
}
h1 { color: #555477 !important; }
</style>
""", unsafe_allow_html=True)

# Keep embedded Matplotlib charts within the dashboard's light palette.
plt.rcParams.update({
    "text.color": "#555477",
    "axes.labelcolor": "#555477",
    "axes.titlecolor": "#555477",
    "axes.edgecolor": "#D8D2E8",
    "xtick.color": "#777693",
    "ytick.color": "#777693",
    "grid.color": "#E7E1F0",
    "legend.labelcolor": "#555477",
    "legend.facecolor": "#FFFEFF",
    "figure.facecolor": "#FFF8F4",
    "axes.facecolor": "#FFFEFF",
    "savefig.facecolor": "#FFF8F4",
    "axes.prop_cycle": plt.cycler(color=[
        "#A9C6F2", "#EAAEBB", "#A9D8C1", "#F1D69B", "#C2B8ED"
    ]),
})

# Load model
@st.cache_resource
def load_model():
    model    = joblib.load("models/churn_model.pkl")
    features = joblib.load("models/model_features.pkl")
    return model, features

@st.cache_data
def load_data():
    return pd.read_csv("data/cleaned_churn_data.csv")

try:
    model, features = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

df_main = load_data()

# Sidebar
st.sidebar.title("Churn Dashboard")
st.sidebar.markdown("---")
tab_choice = st.sidebar.radio(
    "Navigate to:",
    ["Predict Customer", "Segment Analysis", "Business Impact", "Model Insights"],
    index=0,
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Model:** Random Forest (Tuned)")
if model_loaded:
    st.sidebar.markdown("Model status: Loaded")
else:
    st.sidebar.markdown("Model status: Not found. Run the pipeline first.")

# TAB 1: PREDICT CUSTOMER
if tab_choice == "Predict Customer":
    st.title("Customer Churn Prediction")
    st.caption("Assess individual customer churn risk based on their profile.")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Customer Profile")

        tenure          = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
        total_charges   = st.number_input("Total Charges ($)", 0.0, 9000.0,
                                          float(monthly_charges * tenure), step=50.0)

        st.markdown("---")
        contract       = st.selectbox("Contract Type",
                                      ["Month-to-month", "One year", "Two year"])
        payment_method = st.selectbox("Payment Method",
                                      ["Electronic check", "Mailed check",
                                       "Bank transfer (automatic)", "Credit card (automatic)"])
        internet       = st.selectbox("Internet Service",
                                      ["DSL", "Fiber optic", "No"])
        gender         = st.selectbox("Gender",         ["Male", "Female"])
        senior         = st.checkbox("Senior Citizen")
        partner        = st.checkbox("Has Partner")
        dependents     = st.checkbox("Has Dependents")
        paperless      = st.checkbox("Paperless Billing", value=True)
        phone          = st.checkbox("Phone Service",     value=True)

        predict_btn = st.button("Predict Churn Risk", use_container_width=True, type="primary")

    with col2:
        if not model_loaded:
            st.markdown("Model not loaded. Run `python run_pipeline.py` first.")
        elif predict_btn:
            # Build input
            input_data = pd.DataFrame([{
                "tenure":            tenure,
                "MonthlyCharges":    monthly_charges,
                "TotalCharges":      total_charges,
                "SeniorCitizen":     int(senior),
                "gender":            gender,
                "Partner":           "Yes" if partner    else "No",
                "Dependents":        "Yes" if dependents else "No",
                "PhoneService":      "Yes" if phone      else "No",
                "MultipleLines":     "No",
                "InternetService":   internet,
                "OnlineSecurity":    "No",
                "OnlineBackup":      "No",
                "DeviceProtection":  "No",
                "TechSupport":       "No",
                "StreamingTV":       "No",
                "StreamingMovies":   "No",
                "Contract":          contract,
                "PaperlessBilling":  "Yes" if paperless else "No",
                "PaymentMethod":     payment_method,
            }])

            cat_cols = input_data.select_dtypes(include="object").columns
            input_enc = pd.get_dummies(input_data, columns=cat_cols, drop_first=True)
            input_enc = input_enc.reindex(columns=features, fill_value=0)

            probability = model.predict_proba(input_enc)[0][1]

            # Risk level
            if probability < 0.30:
                risk_label = "LOW RISK"
                risk_class = "risk-low"
                action     = "Customer likely to stay. No immediate action required."
            elif probability < 0.60:
                risk_label = "MEDIUM RISK"
                risk_class = "risk-medium"
                action     = "Send an engagement offer. Monitor usage patterns."
            else:
                risk_label = "HIGH RISK"
                risk_class = "risk-high"
                action     = "Make a priority retention call. Offer a contract upgrade or discount."

            st.subheader("Prediction Result")
            st.markdown(f"<p class='{risk_class}'>{risk_label}</p>", unsafe_allow_html=True)
            st.markdown(
                f"<p class='status-message'>{action}</p>",
                unsafe_allow_html=True,
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("Churn Probability", f"{probability:.1%}")
            c2.metric("Retention Probability", f"{1-probability:.1%}")
            c3.metric("Monthly Revenue", f"${monthly_charges:.0f}")

            st.progress(float(probability))

            # Feature importance chart
            st.markdown("### Top Churn Drivers")
            importances = model.feature_importances_
            feat_df = pd.DataFrame({"Feature": features, "Importance": importances})
            feat_df = feat_df.sort_values("Importance", ascending=False).head(12)

            fig, ax = plt.subplots(figsize=(8, 5))
            colors = ["#EAAEBB" if i < 4 else "#A9C6F2" if i < 8 else "#A9D8C1"
                      for i in range(len(feat_df))]
            ax.barh(feat_df["Feature"][::-1], feat_df["Importance"][::-1],
                    color=colors[::-1], alpha=0.88)
            ax.set_xlabel("Feature Importance")
            ax.set_title("Top 12 Churn Drivers (Model-wide)", fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Fill in the customer profile and click **Predict Churn Risk**.")


# TAB 2: SEGMENT ANALYSIS
elif tab_choice == "Segment Analysis":
    st.title("Churn Segment Analysis")
    st.caption("Explore churn patterns across customer segments.")

    df = df_main.copy()
    df["ChurnBinary"] = (df["Churn"] == "Yes").astype(int)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers",  f"{len(df):,}")
    col2.metric("Churned",          f"{df['ChurnBinary'].sum():,}")
    col3.metric("Churn Rate",       f"{df['ChurnBinary'].mean():.1%}")
    col4.metric("Monthly Rev at Risk", f"${df.loc[df['Churn']=='Yes','MonthlyCharges'].sum():,.0f}")

    st.markdown("---")

    # Contract
    st.subheader("Churn Rate by Contract Type")
    ct = df.groupby("Contract")["ChurnBinary"].mean().reset_index()
    ct.columns = ["Contract", "Churn Rate"]
    fig, ax = plt.subplots(figsize=(8, 3))
    colors = ["#EAAEBB" if v > 0.3 else "#F1D69B" if v > 0.1 else "#A9D8C1" for v in ct["Churn Rate"]]
    ax.barh(ct["Contract"], ct["Churn Rate"] * 100, color=colors, alpha=0.88)
    ax.set_xlabel("Churn Rate (%)")
    ax.axvline(df["ChurnBinary"].mean() * 100, color="#B7AEEB", linestyle="--",
               linewidth=1, label="Average")
    ax.legend()
    for i, row in ct.iterrows():
        ax.text(row["Churn Rate"] * 100 + 0.3, i, f"{row['Churn Rate']:.1%}", va="center")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Internet Service")
        ct2 = df.groupby("InternetService")["ChurnBinary"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(ct2["InternetService"], ct2["ChurnBinary"] * 100,
               color=["#A9C6F2", "#EAAEBB", "#A9D8C1"], alpha=0.88)
        ax.set_ylabel("Churn Rate (%)")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        st.subheader("Tenure Segments")
        df["TenureSeg"] = pd.cut(df["tenure"], bins=[0,12,24,48,72],
                                  labels=["0-12", "13-24", "25-48", "49-72"])
        ct3 = df.groupby("TenureSeg", observed=True)["ChurnBinary"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(6, 3))
        cols = ["#EAAEBB", "#F1D69B", "#A9C6F2", "#A9D8C1"]
        ax.bar(ct3["TenureSeg"].astype(str), ct3["ChurnBinary"] * 100, color=cols, alpha=0.88)
        ax.set_ylabel("Churn Rate (%)"); ax.set_xlabel("Tenure (months)")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close()


# TAB 3: BUSINESS IMPACT
elif tab_choice == "Business Impact":
    st.title("Business Impact Analysis")
    st.caption("Revenue at risk and retention ROI calculator.")

    df = df_main.copy()
    churned  = df[df["Churn"] == "Yes"]
    retained = df[df["Churn"] == "No"]

    monthly_risk = churned["MonthlyCharges"].sum()
    annual_risk  = monthly_risk * 12
    avg_charge   = churned["MonthlyCharges"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers Lost",       f"{len(churned):,}")
    c2.metric("Monthly Rev Lost",     f"${monthly_risk:,.0f}")
    c3.metric("Annual Rev at Risk",   f"${annual_risk:,.0f}")
    c4.metric("Avg Churned Charge",   f"${avg_charge:.2f}/mo")

    st.markdown("---")
    st.subheader("Retention ROI Calculator")
    col1, col2 = st.columns(2)
    with col1:
        retention_rate = st.slider("If we retain X% of at-risk customers:", 5, 80, 30)
        cost_per_customer = st.number_input("Retention cost per customer ($):", 0, 500, 50)
    with col2:
        customers_retained = int(len(churned) * retention_rate / 100)
        revenue_saved   = customers_retained * avg_charge * 12
        retention_cost  = customers_retained * cost_per_customer
        net_roi         = revenue_saved - retention_cost

        st.metric("Customers Retained", f"{customers_retained:,}")
        st.metric("Annual Revenue Saved", f"${revenue_saved:,.0f}")
        st.metric("Retention Cost",       f"${retention_cost:,.0f}")
        if net_roi > 0:
            st.metric("Net ROI", f"${net_roi:,.0f}", delta="Positive")
        else:
            st.metric("Net ROI", f"${net_roi:,.0f}", delta="Negative")

    # Revenue by contract
    st.markdown("---")
    st.subheader("Revenue at Risk by Contract Type")
    contract_risk = churned.groupby("Contract")["MonthlyCharges"].agg(["sum","count","mean"]).reset_index()
    contract_risk.columns = ["Contract", "Monthly Rev at Risk", "Customers Lost", "Avg Monthly Charge"]
    contract_risk["Annual Rev at Risk"] = contract_risk["Monthly Rev at Risk"] * 12
    st.dataframe(contract_risk.style.format({
        "Monthly Rev at Risk": "${:,.0f}",
        "Annual Rev at Risk":  "${:,.0f}",
        "Avg Monthly Charge":  "${:.2f}",
    }), use_container_width=True)


# TAB 4: MODEL INSIGHTS
elif tab_choice == "Model Insights":
    st.title("Model Insights")
    st.caption("Model performance, feature importance, and comparison.")

    # Load model comparison
    try:
        comp_df = pd.read_csv("reports/model_comparison.csv")
        st.subheader("Model Comparison")
        st.dataframe(comp_df.style.highlight_max(
            subset=["Accuracy","ROC-AUC","F1-Score"], color="#DDF1E7"
        ), use_container_width=True)
    except FileNotFoundError:
        st.info("Run the pipeline first to see model comparison results.")

    col1, col2 = st.columns(2)
    for fname, title, col in [
        ("reports/fig8_roc_curves.png",        "ROC Curves",         col1),
        ("reports/fig9_confusion_matrix.png",  "Confusion Matrix",   col2),
        ("reports/fig10_feature_importance.png","Feature Importance", col1),
        ("reports/fig12_probability_threshold.png","Threshold Analysis", col2),
    ]:
        if os.path.exists(fname):
            col.subheader(title)
            col.image(fname, width="stretch")

    if os.path.exists("reports/best_hyperparams.csv"):
        st.subheader("Best Hyperparameters (GridSearchCV)")
        hp = pd.read_csv("reports/best_hyperparams.csv")
        st.dataframe(hp, use_container_width=True)
