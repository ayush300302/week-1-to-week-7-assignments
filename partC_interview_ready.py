# ============================================================
# Assignment — Week 04 · Day 22 (PM Session)
# PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
# Part C — Interview Ready (20%)
# ============================================================

import pandas as pd
import numpy as np

np.random.seed(42)

# ── Recreate dataset ────────────────────────────────────────
n = 600
df = pd.DataFrame({
    "Area_sqft"   : np.random.randint(500, 5000, n),
    "Bedrooms"    : np.random.randint(1, 6, n),
    "Age_years"   : np.random.randint(0, 40, n),
    "Distance_km" : np.round(np.random.uniform(1, 50, n), 1),
    "Furnished"   : np.random.choice([0, 1], n),
})
df["Price_lakhs"] = (
    0.015 * df["Area_sqft"] + 2.5 * df["Bedrooms"] -
    0.3   * df["Age_years"] - 0.4 * df["Distance_km"] +
    3.0   * df["Furnished"] + np.random.normal(0, 5, n)
).clip(lower=10).round(2)
df["Loan_Approved"] = (df["Price_lakhs"] < df["Price_lakhs"].median()).astype(int)


# ─────────────────────────────────────────
# Q1: Types of Machine Learning — Written
# ─────────────────────────────────────────

print("=" * 60)
print("Q1: Types of Machine Learning")
print("=" * 60)
print("""
1. SUPERVISED LEARNING:
   - The algorithm learns from LABELLED training data.
   - Each input has a corresponding correct output.
   - Goal: Learn the mapping function f(X) → y.

   Sub-types:
     a) Regression     → Predict continuous output
        Example: Predicting house prices, stock returns, temperature.
     b) Classification → Predict discrete class label
        Example: Email spam detection, disease diagnosis, fraud detection.

   Algorithms: Linear Regression, Logistic Regression, SVM, Random Forest.

2. UNSUPERVISED LEARNING:
   - The algorithm learns from UNLABELLED data.
   - No correct answers provided — find hidden patterns/structure.
   - Goal: Discover underlying groupings or representations.

   Sub-types:
     a) Clustering      → Group similar data points.
        Example: Customer segmentation, document grouping.
     b) Dimensionality Reduction → Compress features.
        Example: PCA for visualisation, autoencoders.
     c) Anomaly Detection → Find unusual patterns.
        Example: Credit card fraud, network intrusion.

   Algorithms: K-Means, DBSCAN, PCA, t-SNE, Autoencoders.

3. REINFORCEMENT LEARNING:
   - An AGENT learns by interacting with an ENVIRONMENT.
   - Receives REWARDS for good actions and PENALTIES for bad ones.
   - Goal: Learn a policy that maximises cumulative reward.

   Example: Training a robot to walk, game-playing AI (AlphaGo,
            chess engines), self-driving car navigation.

   Key Terms: Agent, Environment, State, Action, Reward, Policy.

Summary:
  Supervised   → Labelled data → Predict output
  Unsupervised → Unlabelled data → Find structure
  Reinforcement→ Interaction + rewards → Learn behaviour
""")


# ─────────────────────────────────────────
# Q2 (Coding): Filter & compute avg
# using Pandas
# ─────────────────────────────────────────

print("=" * 60)
print("Q2: Filter Dataset & Compute Feature Average")
print("=" * 60)

# Filter where Loan is Approved
approved = df[df["Loan_Approved"] == 1]
print(f"\nTotal rows        : {len(df)}")
print(f"Loan Approved (1) : {len(approved)} rows ({len(approved)/len(df)*100:.1f}%)")

# Compute averages for the subset
avg_area     = approved["Area_sqft"].mean()
avg_bedrooms = approved["Bedrooms"].mean()
avg_price    = approved["Price_lakhs"].mean()
avg_age      = approved["Age_years"].mean()

print(f"\nAverages for Loan-Approved subset:")
print(f"  Avg Area_sqft    : {avg_area:.2f}")
print(f"  Avg Bedrooms     : {avg_bedrooms:.2f}")
print(f"  Avg Price_lakhs  : {avg_price:.2f}")
print(f"  Avg Age_years    : {avg_age:.2f}")

# Filter high-value houses
high_value = df[df["Price_lakhs"] > df["Price_lakhs"].mean()]
print(f"\nHigh-value houses (above mean price {df['Price_lakhs'].mean():.2f}):")
print(f"  Count            : {len(high_value)}")
print(f"  Avg Area_sqft    : {high_value['Area_sqft'].mean():.2f}")
print(f"  Loan Approval %  : {high_value['Loan_Approved'].mean() * 100:.2f}%")

# Using Pandas groupby for average per Furnished status
furnished_avg = df.groupby("Furnished")["Price_lakhs"].mean().round(2)
print(f"\nAvg Price by Furnished status:\n{furnished_avg}")
print("  → Furnished houses are priced higher on average, as expected.")


# ─────────────────────────────────────────
# Q3: Regression vs Classification — Written
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q3: Regression vs Classification")
print("=" * 60)
print("""
Regression:
  - Predicts a CONTINUOUS numeric output.
  - The predicted value can be any number within a range.
  - Output is a real-valued quantity like price, weight, or score.

  Real-world examples:
    → Predicting house prices (₹52 lakhs)
    → Forecasting stock closing price (₹1,430.50)
    → Estimating fuel efficiency (32.4 km/l)

  Evaluation: MSE, RMSE, MAE, R² (coefficient of determination)

Classification:
  - Predicts a DISCRETE class label from a fixed set of categories.
  - Output is one of N predefined classes.

  Real-world examples:
    → Loan approval prediction (Yes / No)
    → Spam detection (Spam / Not Spam)
    → Handwritten digit recognition (0–9)

  Evaluation: Accuracy, Precision, Recall, F1-Score, AUC-ROC

Key Differences:
  ┌─────────────┬──────────────────────────┬──────────────────────────┐
  │ Aspect      │ Regression               │ Classification           │
  ├─────────────┼──────────────────────────┼──────────────────────────┤
  │ Output      │ Continuous number        │ Discrete label           │
  │ Question    │ "How much / How many?"   │ "Which category?"        │
  │ Loss fn     │ MSE / MAE                │ Cross-Entropy            │
  │ Example     │ Price_lakhs = 47.3       │ Loan_Approved = 1        │
  └─────────────┴──────────────────────────┴──────────────────────────┘

How to tell them apart:
  Look at the target variable:
    - Numbers with decimals or wide range → Regression
    - Fixed set of labels or integers (0/1, cat/dog) → Classification
""")
