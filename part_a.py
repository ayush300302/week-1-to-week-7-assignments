# Part A — Concept Application (PM Session)
# Topics: Data Loading, EDA, Preprocessing, Train-Test Split, Feature Scaling, Model Training
# Dataset: SUV Purchase Dataset (Kaggle)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression

# ── 1. Data Loading & Exploration ──────────────────────────────────────────────

df = pd.read_csv("suv_data.csv")

print("=" * 55)
print("         SUV PURCHASE DATASET — EXPLORATION")
print("=" * 55)

print("\n── First 5 Rows ──")
print(df.head().to_string())

print(f"\n── Shape: {df.shape[0]} rows × {df.shape[1]} columns ──")

print("\n── Column Names ──")
for col in df.columns:
    print(f"  • {col}")

print("\n── Data Types ──")
print(df.dtypes.to_string())

print("\n── Missing Values ──")
missing = df.isnull().sum()
print(missing.to_string())
if missing.sum() == 0:
    print("  → No missing values found ✓")

print("\n── Basic Statistics ──")
print(df.describe().round(2).to_string())

print("\n── Target Distribution ──")
vc = df["Purchased"].value_counts()
print(f"  Not Purchased (0): {vc.get(0, 0)}")
print(f"  Purchased     (1): {vc.get(1, 0)}")

# ── 2. Data Preprocessing ──────────────────────────────────────────────────────

# Drop rows with missing values (if any)
df.dropna(inplace=True)

# Encode Gender: Male → 1, Female → 0
le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])

print("\n── Gender Encoding ──")
print(f"  Classes: {list(le.classes_)} → {list(range(len(le.classes_)))}")

# Select features and target
X = df[["Age", "EstimatedSalary"]]
y = df["Purchased"]

print("\n── Features Selected: Age, EstimatedSalary ──")
print(f"  X shape: {X.shape}")
print(f"  y shape: {y.shape}")

# ── 3. Train-Test Split (80 / 20) ──────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print("\n── Train-Test Split (80/20) ──")
print(f"  Training set : {X_train.shape[0]} samples")
print(f"  Testing  set : {X_test.shape[0]} samples")
print(f"  Train target distribution:\n{y_train.value_counts().to_string()}")

# ── 4. Feature Scaling (Standard Scaling) ─────────────────────────────────────

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("\n── Feature Scaling Applied ──")
print(f"  Mean (from training) : {scaler.mean_.round(2)}")
print(f"  Std  (from training) : {scaler.scale_.round(2)}")
print(f"  Scaled X_train (first 5 rows):\n{X_train_scaled[:5].round(4)}")

# ── 5. Model Training (Logistic Regression) ────────────────────────────────────

model = LogisticRegression(random_state=42, max_iter=200)
model.fit(X_train_scaled, y_train)

print("\n── Logistic Regression Trained ──")
print(f"  Intercept  : {model.intercept_.round(4)}")
print(f"  Coefficient (Age, Salary): {model.coef_.round(4)}")
print(f"  Classes    : {model.classes_}")

# Quick sanity check on training accuracy
train_acc = model.score(X_train_scaled, y_train)
print(f"\n  Training Accuracy : {train_acc * 100:.2f}%")
print("\n  ✓ Model is ready for evaluation (see part_b.py)")
