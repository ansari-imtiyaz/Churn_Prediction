"""
clean.py
--------
Step 1: Load raw Telco churn data, clean, validate and save.

Issues handled:
  - TotalCharges stored as string with spaces → convert to numeric
  - Missing values (11 rows with TotalCharges = " ")
  - Whitespace stripping across all string columns
  - Duplicate detection
  - Data quality report saved to reports/
"""

import pandas as pd
import numpy as np
import os

os.makedirs("data",    exist_ok=True)
os.makedirs("reports", exist_ok=True)


def clean_raw_data(path: str = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv") -> tuple[pd.DataFrame, pd.DataFrame]:
    issues = []
    df = pd.read_csv(path)
    n_raw = len(df)

    # ── 1. TotalCharges: spaces → NaN → float ────────────────────────────
    blank_mask = df["TotalCharges"].astype(str).str.strip() == ""
    n_blank = blank_mask.sum()
    if n_blank:
        issues.append({"check": "TotalCharges blank/space strings", "affected": int(n_blank), "action": "Converted to NaN"})
    df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # ── 2. Drop remaining NaN rows ────────────────────────────────────────
    n_before = len(df)
    df.dropna(inplace=True)
    n_dropped = n_before - len(df)
    if n_dropped:
        issues.append({"check": "Rows with NaN after coercion", "affected": int(n_dropped), "action": "Dropped"})

    # ── 3. Strip whitespace from all string columns ───────────────────────
    obj_cols = df.select_dtypes(include="object").columns
    df[obj_cols] = df[obj_cols].apply(lambda col: col.str.strip())
    issues.append({"check": "Whitespace in string columns", "affected": len(obj_cols), "action": "Stripped"})

    # ── 4. Duplicate check ────────────────────────────────────────────────
    n_dupes = df.duplicated().sum()
    if n_dupes:
        df.drop_duplicates(inplace=True)
        issues.append({"check": "Duplicate rows", "affected": int(n_dupes), "action": "Removed"})
    else:
        issues.append({"check": "Duplicate rows", "affected": 0, "action": "None found"})

    # ── 5. Validate ranges ────────────────────────────────────────────────
    for col, lo, hi in [("tenure", 0, 120), ("MonthlyCharges", 0, 200), ("TotalCharges", 0, 15000)]:
        bad = ((df[col] < lo) | (df[col] > hi)).sum()
        if bad:
            issues.append({"check": f"Implausible {col}", "affected": int(bad), "action": "Flagged"})

    qc = pd.DataFrame(issues)
    qc.index = range(1, len(qc) + 1)

    print(f"  Raw rows:     {n_raw}")
    print(f"  Clean rows:   {len(df)}")
    print(f"  QC issues:    {len(issues)}")

    return df, qc


if __name__ == "__main__":
    df, qc = clean_raw_data()
    df.to_csv("data/cleaned_churn_data.csv", index=False)
    qc.to_csv("reports/cleaning_quality_report.csv")
    print("\n  Cleaning QC Report:")
    print(qc.to_string())
    print("\n  Saved: data/cleaned_churn_data.csv")
