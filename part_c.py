# Part C — Interview Ready (PM Session)
# Conceptual Questions + Live Code Demonstrations

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score
import numpy as np

print("=" * 60)
print("        INTERVIEW PREPARATION — LOGISTIC REGRESSION")
print("=" * 60)

# ─────────────────────────────────────────────────────────────────────────────
# Q1 — What is Logistic Regression? Is it classification or regression?
# ─────────────────────────────────────────────────────────────────────────────

print("""
Q1: What is Logistic Regression? Is it classification or regression?
──────────────────────────────────────────────────────────────────────
ANSWER:

Logistic Regression is a SUPERVISED LEARNING CLASSIFICATION algorithm.
Despite having "regression" in its name, it is used to predict discrete
class labels, not continuous values.

How it works:
  1. Computes a linear combination of input features:
       z = w₁x₁ + w₂x₂ + ... + b

  2. Passes z through the sigmoid function to get a probability:
       P(y=1|X) = σ(z) = 1 / (1 + e⁻ᶻ)

  3. Applies a threshold (typically 0.5):
       P ≥ 0.5  →  Class 1 (Purchased)
       P < 0.5  →  Class 0 (Not Purchased)

Why "regression" in the name?
  The internal step is a linear regression, but the final output is a
  class label — making it a classifier overall.

Key characteristics:
  • Binary output (can be extended to multi-class with Softmax)
  • Outputs interpretable probabilities
  • Assumes linear decision boundary
  • Fast to train and easy to interpret
  • Works well when classes are linearly separable
""")

# ─────────────────────────────────────────────────────────────────────────────
# Q2 (Coding) — Train-Test Split + Standard Scaling
# ─────────────────────────────────────────────────────────────────────────────

print("""
Q2: Write code to perform train-test split and scaling.
──────────────────────────────────────────────────────────────────────
""")

# Load data
df = pd.read_csv("suv_data.csv")
df.dropna(inplace=True)

le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])

X = df[["Age", "EstimatedSalary"]]
y = df["Purchased"]

# ── Train-Test Split ──
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,    # 20% test data
    random_state=42    # reproducibility
)

print(f"  Training set : {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.0f}%)")
print(f"  Testing  set : {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.0f}%)")

# ── Standard Scaling ──
# IMPORTANT: fit ONLY on training data to prevent data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # learns mean & std from train
X_test_scaled  = scaler.transform(X_test)         # applies same params to test

print(f"\n  Scaler Mean  : {scaler.mean_.round(2)}")
print(f"  Scaler Std   : {scaler.scale_.round(2)}")
print(f"\n  Before scaling — Age range: {X['Age'].min()} to {X['Age'].max()}")
print(f"  After  scaling — Age range: {X_train_scaled[:,0].min():.2f} to {X_train_scaled[:,0].max():.2f}")
print("""
  Key Rule: NEVER fit the scaler on test data.
  Fitting on test data would cause data leakage — the model would
  indirectly "see" test statistics during training.
""")

# ─────────────────────────────────────────────────────────────────────────────
# Q3 — What is a Confusion Matrix? What does it represent?
# ─────────────────────────────────────────────────────────────────────────────

print("""
Q3: What is a Confusion Matrix? What does it represent?
──────────────────────────────────────────────────────────────────────
ANSWER:

A Confusion Matrix is a 2×2 table (for binary classification) that
summarises the performance of a classification model by comparing
actual labels vs. predicted labels.

Structure:
                  Predicted: 0        Predicted: 1
  Actual: 0    True Negative (TN)  False Positive (FP)
  Actual: 1    False Negative (FN) True Positive  (TP)

Definitions:
  TN — Correctly predicted "Not Purchased" → model is right on negatives
  TP — Correctly predicted "Purchased"     → model is right on positives
  FP — Predicted "Purchased" but wrong     → Type I Error (false alarm)
  FN — Predicted "Not Purchased" but wrong → Type II Error (missed detection)

Derived Metrics:
  Accuracy  = (TP + TN) / Total
  Precision = TP / (TP + FP)   → Of those predicted Purchased, how many did?
  Recall    = TP / (TP + FN)   → Of all actual Purchases, how many were caught?
  F1 Score  = 2 × (P × R) / (P + R)

Live Demo:
""")

# Live confusion matrix on SUV data
model = LogisticRegression(random_state=42, max_iter=200)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print(f"  Confusion Matrix on SUV Dataset:\n  {cm}")
print(f"\n  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
print(f"  Accuracy  = ({tp}+{tn}) / {len(y_test)} = {accuracy_score(y_test, y_pred)*100:.2f}%")
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
print(f"  Precision = {tp}/({tp}+{fp}) = {precision:.2f}")
print(f"  Recall    = {tp}/({tp}+{fn}) = {recall:.2f}")
