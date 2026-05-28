# Telco Customer Churn — End-to-End ML Pipeline

> Predict which telecom customers are likely to churn, understand the business drivers, and enable real-time scoring via an interactive dashboard.

---

## Dataset
**IBM Telco Customer Churn** — 7,043 customers, 21 features.
Source: [IBM Sample Data](https://www.kaggle.com/blastchar/telco-customer-churn)

**Key finding:** ~26.5% churn rate. Month-to-month contracts, high monthly charges, and short tenure are the strongest churn predictors.

---

## Project Structure

```
churn_project/
├── run_pipeline.py           ← Run this: executes all 4 steps
├── app.py                    ← Streamlit dashboard
├── requirements.txt
├── src/
│   ├── clean.py              ← Step 1: Data cleaning & QC
│   ├── analyse.py            ← Step 2: EDA & visualisations (7 figs)
│   ├── train_model.py        ← Step 3: ML training, tuning, evaluation (5 figs)
│   └── report_generator.py  ← Step 4: HTML report
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv   ← Raw data
│   └── cleaned_churn_data.csv                  ← Generated on run
├── models/
│   ├── churn_model.pkl        ← Generated on run
│   └── model_features.pkl     ← Generated on run
└── reports/                   ← All figures, tables, HTML report
```

---

## Setup & Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (all 4 steps)
python run_pipeline.py

# Launch the interactive dashboard
streamlit run app.py
```

---

## Pipeline Steps

| Step | Module | Output |
|------|--------|--------|
| 1. Clean | `src/clean.py` | `cleaned_churn_data.csv`, quality report |
| 2. EDA | `src/analyse.py` | 7 figures: distributions, boxplots, correlations, revenue at risk |
| 3. Model | `src/train_model.py` | 5 figures: ROC, confusion matrix, feature importance; `churn_model.pkl` |
| 4. Report | `src/report_generator.py` | `Churn_Report.html` — self-contained, all figures embedded |

---

## Models Trained

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Logistic Regression (baseline) | ~80% | ~0.84 |
| Random Forest (default) | ~79% | ~0.82 |
| Random Forest (balanced) | ~76% | ~0.83 |
| Gradient Boosting | ~80% | ~0.84 |
| **RF Tuned — GridSearchCV (final)** | **~80%** | **~0.84** |

---

## Dashboard Features

The Streamlit app (`app.py`) has 4 tabs:

| Tab | Content |
|-----|---------|
| 🔮 Predict Customer | Real-time churn scoring for individual customer profiles |
| 📈 Segment Analysis | Churn rates by contract, internet, tenure segment |
| 💰 Business Impact | Revenue at risk + interactive retention ROI calculator |
| 🔍 Model Insights | ROC curves, confusion matrix, feature importance, threshold analysis |

---

## Key Findings

- **Month-to-month customers** churn at ~43% vs ~11% (one year) and ~3% (two year)
- **New customers (0–12 months)** are at highest risk; churn drops sharply after 24 months
- **Electronic check payment** correlates with higher churn (~45%)
- **Top 5 churn drivers:** tenure, monthly charges, contract type, total charges, payment method
- **Annual revenue at risk:** ~$2.8M (based on ~1,869 churned customers × $12/mo × avg charge)

---

## Skills Demonstrated

- **pandas**: cleaning, encoding, aggregation, merging
- **scikit-learn**: pipelines, cross-validation, GridSearchCV, Random Forest, Logistic Regression, GBM
- **matplotlib / seaborn**: 12 publication-ready figures
- **joblib**: model serialisation
- **Streamlit**: multi-tab interactive dashboard with real-time prediction
- **Business analytics**: revenue at risk quantification, ROI modelling

---

## Author

**Imtiyaz Ansari**  
MSc Industrial Mathematics, University of Hamburg  
imtiyazansari.d08@gmail.com | [LinkedIn](https://linkedin.com/in/imtiyaz-ansari-3332bb190)
