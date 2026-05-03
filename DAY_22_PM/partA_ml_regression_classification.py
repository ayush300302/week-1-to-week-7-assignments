# ============================================================
# Assignment — Week 04 · Day 22 (PM Session)
# PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
# Part A — Concept Application (40%)
# Topics: Types of ML, Regression, Classification, Pandas
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

np.random.seed(42)

# ─────────────────────────────────────────
# Generate synthetic dataset (600 rows)
# House dataset: price prediction + approval
# ─────────────────────────────────────────

n = 600
data = {
    "HouseID"       : range(1, n + 1),
    "Area_sqft"     : np.random.randint(500, 5000, n),
    "Bedrooms"      : np.random.randint(1, 6, n),
    "Bathrooms"     : np.random.randint(1, 4, n),
    "Age_years"     : np.random.randint(0, 40, n),
    "Distance_km"   : np.round(np.random.uniform(1, 50, n), 1),
    "Floors"        : np.random.randint(1, 5, n),
    "Furnished"     : np.random.choice([0, 1], n),
    "City_Tier"     : np.random.choice([1, 2, 3], n),
}
df = pd.DataFrame(data)

# Continuous target → Regression
df["Price_lakhs"] = (
    0.015 * df["Area_sqft"] +
    2.5   * df["Bedrooms"]  +
    1.8   * df["Bathrooms"] -
    0.3   * df["Age_years"] -
    0.4   * df["Distance_km"] +
    3.0   * df["Furnished"] +
    np.random.normal(0, 5, n)
).round(2)
df["Price_lakhs"] = df["Price_lakhs"].clip(lower=10)

# Binary target → Classification (Loan approved if price < median)
median_price = df["Price_lakhs"].median()
df["Loan_Approved"] = (df["Price_lakhs"] < median_price).astype(int)

# Introduce missing values
missing_idx = np.random.choice(n, 30, replace=False)
df.loc[missing_idx[:15], "Age_years"]   = np.nan
df.loc[missing_idx[15:], "Distance_km"] = np.nan

print("=" * 60)
print("Dataset Overview")
print("=" * 60)
print(f"Shape   : {df.shape}")
print(f"Columns : {list(df.columns)}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nMissing values:\n{df.isnull().sum()}")


# ─────────────────────────────────────────
# Q1: Identify ML Problem Type
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q1: Identify ML Problem Type")
print("=" * 60)
print("""
Problem Type Identification:
  This dataset can be used for TWO ML tasks:

  Task 1 — SUPERVISED LEARNING → REGRESSION:
    Target: Price_lakhs (continuous numeric value)
    Justification: The target variable is a real-valued number
    (house price in lakhs). We are predicting "how much" — not
    "which category". This is a classic regression problem.

  Task 2 — SUPERVISED LEARNING → CLASSIFICATION:
    Target: Loan_Approved (binary: 0 or 1)
    Justification: The target is a discrete label with two classes.
    We are predicting "approved or not" — a yes/no decision.
    This is a binary classification problem.

  Learning Type: SUPERVISED LEARNING in both cases because:
    - Labelled data exists (we have both features AND targets).
    - The model learns the mapping from inputs to known outputs.
    - If no labels were present → Unsupervised (e.g., clustering).
""")


# ─────────────────────────────────────────
# Q2: Data Handling with Pandas
# Load, handle missing, select features
# ─────────────────────────────────────────

print("=" * 60)
print("Q2: Data Handling — Missing Values & Feature Selection")
print("=" * 60)

print(f"\nBefore handling → Missing values:\n{df.isnull().sum()}")

# Fill missing with column median
df["Age_years"]   = df["Age_years"].fillna(df["Age_years"].median())
df["Distance_km"] = df["Distance_km"].fillna(df["Distance_km"].median())

print(f"\nAfter fillna(median) → Missing values:\n{df.isnull().sum()}")

# Select relevant features for regression
reg_features = ["Area_sqft", "Bedrooms", "Bathrooms", "Age_years",
                "Distance_km", "Furnished"]
cls_features = ["Area_sqft", "Bedrooms", "Age_years", "Distance_km", "Furnished"]

df_reg = df[reg_features + ["Price_lakhs"]]
df_cls = df[cls_features + ["Loan_Approved"]]

print(f"\nRegression features selected: {reg_features}")
print(f"Classification features selected: {cls_features}")
print(f"\nRegression dataset shape  : {df_reg.shape}")
print(f"Classification dataset shape: {df_cls.shape}")


# ─────────────────────────────────────────
# Q3: Regression Task — Manual Linear Model
# Predict Price_lakhs, compute MSE
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q3: Regression Task — Manual Linear Regression")
print("=" * 60)

# Features and target
X = df[reg_features].values.astype(float)
y = df["Price_lakhs"].values.astype(float)

# Add bias column
X_b = np.column_stack([np.ones(len(X)), X])

# Least squares solution
w = np.linalg.lstsq(X_b, y, rcond=None)[0]
y_pred = X_b @ w

mse = np.mean((y - y_pred) ** 2)
rmse = mse ** 0.5
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2 = 1 - ss_res / ss_tot

print(f"\nFeatures used  : {reg_features}")
print(f"Weights learned: {dict(zip(['bias'] + reg_features, w.round(4)))}")
print(f"\nMSE            : {mse:.4f}")
print(f"RMSE           : {rmse:.4f}")
print(f"R² Score       : {r2:.4f}")

# Plot actual vs predicted
plt.figure(figsize=(7, 4))
plt.scatter(y, y_pred, s=8, color="#4A90D9", alpha=0.5)
plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--", linewidth=1.5, label="Perfect fit")
plt.title("Q3: Actual vs Predicted House Price")
plt.xlabel("Actual Price (lakhs)")
plt.ylabel("Predicted Price (lakhs)")
plt.legend()
plt.tight_layout()
plt.savefig("q3_regression.png", dpi=120)
plt.close()
print("Plot saved → q3_regression.png")

# Sample predictions
print(f"\nSample Predictions (first 5):")
for i in range(5):
    print(f"  Actual: {y[i]:.2f}  Predicted: {y_pred[i]:.2f}  Error: {abs(y[i]-y_pred[i]):.2f}")


# ─────────────────────────────────────────
# Q4: Classification Task
# Threshold-based, compute accuracy
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q4: Classification Task — Threshold-Based")
print("=" * 60)

# Use median price as threshold
threshold = df["Price_lakhs"].median()
y_true_cls = df["Loan_Approved"].values
y_pred_cls = (df["Price_lakhs"] < threshold).astype(int).values

correct = np.sum(y_true_cls == y_pred_cls)
accuracy = correct / len(y_true_cls) * 100

# Confusion matrix components
tp = np.sum((y_pred_cls == 1) & (y_true_cls == 1))
tn = np.sum((y_pred_cls == 0) & (y_true_cls == 0))
fp = np.sum((y_pred_cls == 1) & (y_true_cls == 0))
fn = np.sum((y_pred_cls == 0) & (y_true_cls == 1))

precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall    = tp / (tp + fn) if (tp + fn) > 0 else 0

print(f"\nThreshold used  : Price < {threshold:.2f} lakhs → Approved")
print(f"Total samples   : {len(y_true_cls)}")
print(f"Correct         : {correct}")
print(f"Accuracy        : {accuracy:.2f}%")
print(f"\nConfusion Matrix:")
print(f"  TP={tp}  FP={fp}")
print(f"  FN={fn}  TN={tn}")
print(f"\nPrecision       : {precision:.4f}")
print(f"Recall          : {recall:.4f}")


# ─────────────────────────────────────────
# Q5: Regression vs Classification compare
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q5: Regression vs Classification — Comparison")
print("=" * 60)
print("""
┌──────────────────────┬────────────────────────────┬────────────────────────────┐
│ Aspect               │ Regression                 │ Classification             │
├──────────────────────┼────────────────────────────┼────────────────────────────┤
│ Output Type          │ Continuous number          │ Discrete class label       │
│ Our Example          │ Price_lakhs (₹ value)      │ Loan_Approved (0 or 1)     │
│ Use Cases            │ Price, salary, temperature │ Fraud, spam, diagnosis     │
│ Evaluation Metrics   │ MSE, RMSE, R²              │ Accuracy, Precision, F1    │
│ Loss Function        │ Mean Squared Error         │ Cross-Entropy / 0-1 Loss   │
│ Output Range         │ Any real number            │ Fixed set of labels        │
│ Common Models        │ Linear, Polynomial Reg.    │ Logistic Reg., SVM, Tree   │
└──────────────────────┴────────────────────────────┴────────────────────────────┘

Our dataset results:
  Regression    → RMSE = {:.2f} lakhs, R² = {:.4f}
  Classification → Accuracy = {:.2f}%
""".format(rmse, r2, accuracy))
