# Part C — Interview Ready
# Topics: Logistic Regression concepts, train-test split code, confusion matrix

# ─────────────────────────────────────────────────────────────────────────────
# Q1 — What is Logistic Regression? Is it classification or regression?
# ─────────────────────────────────────────────────────────────────────────────

"""
ANSWER — Q1:

Logistic Regression is a SUPERVISED CLASSIFICATION algorithm despite the word
"regression" in its name.

It models the probability that a given input belongs to a particular class
(e.g., "Will this customer buy an SUV?") using the sigmoid (logistic) function:

        P(y=1 | X) = 1 / (1 + e^(-(w·X + b)))

The output is always in the range [0, 1]. A threshold (usually 0.5) converts
this probability into a class label:
  - P ≥ 0.5  →  Class 1 (e.g., Purchased)
  - P < 0.5  →  Class 0 (e.g., Not Purchased)

Key points:
  • It is a CLASSIFICATION algorithm (binary or multi-class).
  • The "regression" refers to fitting a linear model inside the sigmoid, not
    predicting continuous values.
  • It works well when the classes are linearly separable.
  • Output is interpretable as a probability.
"""

print("Q1 Answer printed above as docstring. See source code for full explanation.\n")

# ─────────────────────────────────────────────────────────────────────────────
# Q2 (Coding) — Train-Test Split + Standard Scaling
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Load dataset
df = pd.read_csv("suv_data.csv")
df.dropna(inplace=True)

le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])

X = df[["Age", "EstimatedSalary"]]
y = df["Purchased"]

# Train-Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Standard Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit on train only
X_test_scaled  = scaler.transform(X_test)         # transform test with same params

print("── Q2: Train-Test Split & Scaling ──")
print(f"Training samples : {X_train.shape[0]}")
print(f"Testing  samples : {X_test.shape[0]}")
print(f"\nScaled Training Features (first 3 rows):\n{X_train_scaled[:3]}")
print(f"\nScaled Testing  Features (first 3 rows):\n{X_test_scaled[:3]}")

# ─────────────────────────────────────────────────────────────────────────────
# Q3 — What is a Confusion Matrix? What does it represent?
# ─────────────────────────────────────────────────────────────────────────────

"""
ANSWER — Q3:

A Confusion Matrix is a table used to evaluate the performance of a
classification model. It compares actual class labels against predicted labels.

Structure (Binary Classification):

                    Predicted: 0       Predicted: 1
  Actual: 0      True Negative (TN)  False Positive (FP)
  Actual: 1      False Negative (FN) True Positive (TP)

What each cell means:
  TN — Model correctly predicted the negative class.
  FP — Model incorrectly predicted positive (Type I error / false alarm).
  FN — Model missed a positive case (Type II error / missed detection).
  TP — Model correctly predicted the positive class.

Derived Metrics:
  Accuracy  = (TP + TN) / (TP + TN + FP + FN)
  Precision = TP / (TP + FP)
  Recall    = TP / (TP + FN)
  F1 Score  = 2 × (Precision × Recall) / (Precision + Recall)

In the SUV dataset context:
  - TP: Correctly predicted "Will Purchase"
  - TN: Correctly predicted "Will Not Purchase"
  - FP: Predicted "Will Purchase" but customer did NOT purchase
  - FN: Predicted "Will Not Purchase" but customer DID purchase
"""

print("\nQ3 Answer printed above as docstring. See source code for full explanation.")
