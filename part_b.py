# Part B — Stretch Problem
# Topics: Model Evaluation, Decision Boundary Visualization, Test Size Comparison

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# ── Data Preparation (reusable helper) ────────────────────────────────────────

def load_and_preprocess():
    df = pd.read_csv("suv_data.csv")
    df.dropna(inplace=True)
    le = LabelEncoder()
    df["Gender"] = le.fit_transform(df["Gender"])
    X = df[["Age", "EstimatedSalary"]].values
    y = df["Purchased"].values
    return X, y

X, y = load_and_preprocess()

# ── 1. Model Evaluation ────────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

model = LogisticRegression(random_state=42)
model.fit(X_train_sc, y_train)

y_pred = model.predict(X_test_sc)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"Accuracy (80/20 split): {accuracy * 100:.2f}%")
print("\nConfusion Matrix:")
print(cm)
print("\nInterpretation:")
print(f"  True Negatives  (TN): {cm[0][0]}  — Correctly predicted 'Not Purchased'")
print(f"  False Positives (FP): {cm[0][1]}  — Predicted 'Purchased', actually 'Not Purchased'")
print(f"  False Negatives (FN): {cm[1][0]}  — Predicted 'Not Purchased', actually 'Purchased'")
print(f"  True Positives  (TP): {cm[1][1]}  — Correctly predicted 'Purchased'")

# ── 2. Visualization ───────────────────────────────────────────────────────────

# Confusion matrix plot
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Purchased", "Purchased"])
disp.plot(cmap="Blues")
plt.title("Confusion Matrix — Logistic Regression (SUV Dataset)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Confusion matrix saved as confusion_matrix.png")

# Decision boundary plot (2D: Age vs EstimatedSalary)
x_min, x_max = X_train_sc[:, 0].min() - 1, X_train_sc[:, 0].max() + 1
y_min, y_max = X_train_sc[:, 1].min() - 1, X_train_sc[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                     np.linspace(y_min, y_max, 300))

Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
plt.scatter(X_train_sc[:, 0], X_train_sc[:, 1], c=y_train,
            cmap="coolwarm", edgecolors="k", s=30, label="Train")
plt.scatter(X_test_sc[:, 0],  X_test_sc[:, 1],  c=y_test,
            cmap="coolwarm", edgecolors="yellow", s=50, marker="*", label="Test")
plt.xlabel("Age (scaled)")
plt.ylabel("Estimated Salary (scaled)")
plt.title("Decision Boundary — Logistic Regression (SUV Dataset)")
plt.legend()
plt.tight_layout()
plt.savefig("decision_boundary.png", dpi=150)
plt.show()
print("Decision boundary saved as decision_boundary.png")

# ── 3. Improvement — Compare Different Test Sizes ─────────────────────────────

splits = {"70/30": 0.30, "75/25": 0.25, "80/20": 0.20}
print("\n── Accuracy across different splits ──")
for label, test_sz in splits.items():
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_sz, random_state=42)
    sc = StandardScaler()
    Xtr_sc = sc.fit_transform(Xtr)
    Xte_sc = sc.transform(Xte)
    m = LogisticRegression(random_state=42)
    m.fit(Xtr_sc, ytr)
    acc = accuracy_score(yte, m.predict(Xte_sc))
    print(f"  Split {label}: Accuracy = {acc * 100:.2f}%")
