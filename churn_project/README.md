# Telco Customer Churn - End-to-End ML Pipeline

> Predict which telecom customers are likely to churn, understand the business drivers, and enable real-time scoring via an interactive dashboard.

---

## Dataset
**IBM Telco Customer Churn** - 7,043 customers, 21 features.
Source: [IBM Sample Data](https://www.kaggle.com/blastchar/telco-customer-churn)

**Key finding:** About 26.5% churn rate. Month-to-month contracts, high monthly charges, and short tenure are the strongest churn predictors.

---

## Project Structure

```
churn_project/
run_pipeline.py: Executes all 4 steps
app.py: Streamlit dashboard
requirements.txt: Project dependencies
src/clean.py: Step 1, data cleaning and quality checks
src/analyse.py: Step 2, exploratory analysis and visualisations
src/train_model.py: Step 3, model training, tuning, and evaluation
src/report_generator.py: Step 4, HTML report generation
data/WA_Fn-UseC_-Telco-Customer-Churn.csv: Raw data
data/cleaned_churn_data.csv: Generated cleaned data
models/churn_model.pkl: Trained model
models/model_features.pkl: Model features
reports/: Figures, tables, and HTML report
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
| 4. Report | `src/report_generator.py` | `Churn_Report.html`, self-contained with all figures embedded |

---

## Models Trained

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Logistic Regression (baseline) | about 80% | about 0.84 |
| Random Forest (default) | about 79% | about 0.82 |
| Random Forest (balanced) | about 76% | about 0.83 |
| Gradient Boosting | about 80% | about 0.84 |
| **RF Tuned - GridSearchCV (final)** | **about 80%** | **about 0.84** |

---

## Dashboard Features

The Streamlit app (`app.py`) has 4 tabs:

| Tab | Content |
|-----|---------|
| Predict Customer | Real-time churn scoring for individual customer profiles |
| Segment Analysis | Churn rates by contract, internet, and tenure segment |
| Business Impact | Revenue at risk and interactive retention ROI calculator |
| Model Insights | ROC curves, confusion matrix, feature importance, threshold analysis |

---

## Key Findings

- **Month-to-month customers** churn at about 43% versus 11% (one year) and 3% (two year)
- **New customers (0-12 months)** are at highest risk; churn drops sharply after 24 months
- **Electronic check payment** correlates with higher churn (about 45%)
- **Top 5 churn drivers:** tenure, monthly charges, contract type, total charges, payment method
- **Annual revenue at risk:** About $2.8M (based on 1,869 churned customers x $12 per month x average charge)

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
