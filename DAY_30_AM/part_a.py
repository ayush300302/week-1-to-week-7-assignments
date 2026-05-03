# Part A — Concept Application
# Topics: Data Loading, Preprocessing, Train-Test Split, Feature Scaling, Logistic Regression Training
# Dataset: SUV Purchase Dataset (Kaggle)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression

# ── 1. Data Loading & Exploration ──────────────────────────────────────────────

df = pd.read_csv("suv_data.csv")

print("── First 5 Rows ──")
print(df.head())

print("\n── Shape ──")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n── Column Names ──")
print(df.columns.tolist())

print("\n── Data Types ──")
print(df.dtypes)

print("\n── Missing Values ──")
print(df.isnull().sum())

# ── 2. Data Preprocessing ──────────────────────────────────────────────────────

# Handle missing values (drop rows with NaN, if any)
df.dropna(inplace=True)

# Encode categorical variable: Gender (Male → 1, Female → 0)
le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])

# Select relevant features and target
X = df[["Age", "EstimatedSalary"]]
y = df["Purchased"]

print("\n── Features (X) — first 5 rows ──")
print(X.head())

print("\n── Target (y) — value counts ──")
print(y.value_counts())

# ── 3. Train-Test Split (80 / 20) ──────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print(f"\n── Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]} ──")

# ── 4. Feature Scaling ─────────────────────────────────────────────────────────

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("\n── Scaled Training Features (first 5 rows) ──")
print(X_train_scaled[:5])

# ── 5. Model Training (Logistic Regression) ────────────────────────────────────

model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

print("\n── Model Trained Successfully ──")
print(f"Intercept : {model.intercept_}")
print(f"Coefs     : {model.coef_}")
