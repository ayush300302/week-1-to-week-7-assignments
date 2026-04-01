# Part B — Stretch Problem (PM Session)
# Topics: Full Model Evaluation, Decision Boundary, Split Size Comparison

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)

# ── Utility: Load & Preprocess ─────────────────────────────────────────────────

def load_data():
    df = pd.read_csv("suv_data.csv")
    df.dropna(inplace=True)
    le = LabelEncoder()
    df["Gender"] = le.fit_transform(df["Gender"])
    X = df[["Age", "EstimatedSalary"]].values
    y = df["Purchased"].values
    return X, y

X, y = load_data()

# ── 1. Model Evaluation ────────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

model = LogisticRegression(random_state=42, max_iter=200)
model.fit(X_train_sc, y_train)

y_pred = model.predict(X_test_sc)
y_prob = model.predict_proba(X_test_sc)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print("=" * 55)
print("          MODEL EVALUATION (80/20 Split)")
print("=" * 55)
print(f"\n  Accuracy : {accuracy * 100:.2f}%")
print(f"\n  Confusion Matrix:\n{cm}")
print(f"\n  True  Negatives (TN): {tn}  — Correctly NOT purchased")
print(f"  False Positives (FP): {fp}  — Wrongly predicted as purchased")
print(f"  False Negatives (FN): {fn}  — Missed actual purchases")
print(f"  True  Positives (TP): {tp}  — Correctly predicted purchased")

print("\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Not Purchased", "Purchased"]))

# ── 2. Visualization ───────────────────────────────────────────────────────────

fig = plt.figure(figsize=(14, 6))
gs  = gridspec.GridSpec(1, 2, figure=fig)

# Plot 1: Confusion Matrix
ax1 = fig.add_subplot(gs[0])
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=["Not Purchased", "Purchased"])
disp.plot(cmap="Blues", ax=ax1, colorbar=False)
ax1.set_title("Confusion Matrix\nLogistic Regression — SUV Dataset", fontsize=12)

# Plot 2: Decision Boundary
ax2 = fig.add_subplot(gs[1])
x_min = X_train_sc[:, 0].min() - 0.5
x_max = X_train_sc[:, 0].max() + 0.5
y_min = X_train_sc[:, 1].min() - 0.5
y_max = X_train_sc[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                     np.linspace(y_min, y_max, 300))
Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

ax2.contourf(xx, yy, Z, alpha=0.25, cmap="RdBu")
scatter_train = ax2.scatter(X_train_sc[:, 0], X_train_sc[:, 1], c=y_train,
                            cmap="RdBu", edgecolors="k", s=25, linewidths=0.5,
                            label="Train")
ax2.scatter(X_test_sc[:, 0], X_test_sc[:, 1], c=y_test,
            cmap="RdBu", edgecolors="gold", s=60, marker="*",
            linewidths=0.8, label="Test")
ax2.set_xlabel("Age (scaled)")
ax2.set_ylabel("Estimated Salary (scaled)")
ax2.set_title("Decision Boundary\nAge vs. EstimatedSalary", fontsize=12)
ax2.legend(loc="lower right", fontsize=8)

plt.tight_layout()
plt.savefig("evaluation_plots.png", dpi=150)
plt.show()
print("\n  Plots saved as evaluation_plots.png")

# ── 3. Improvement — Compare Test Sizes ───────────────────────────────────────

print("\n" + "=" * 55)
print("     ACCURACY COMPARISON ACROSS SPLIT SIZES")
print("=" * 55)

split_results = {}
for label, test_sz in [("70/30", 0.30), ("75/25", 0.25), ("80/20", 0.20)]:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_sz, random_state=42)
    sc = StandardScaler()
    Xtr_sc = sc.fit_transform(Xtr)
    Xte_sc = sc.transform(Xte)
    m = LogisticRegression(random_state=42, max_iter=200)
    m.fit(Xtr_sc, ytr)
    acc = accuracy_score(yte, m.predict(Xte_sc))
    split_results[label] = acc
    print(f"  Split {label} | Train={int((1-test_sz)*100)}% Test={int(test_sz*100)}%"
          f" | Accuracy = {acc*100:.2f}%")

best_split = max(split_results, key=split_results.get)
print(f"\n  Best split: {best_split} with accuracy {split_results[best_split]*100:.2f}%")

# Bar chart for split comparison
fig2, ax = plt.subplots(figsize=(6, 4))
labels = list(split_results.keys())
accs   = [v * 100 for v in split_results.values()]
bars   = ax.bar(labels, accs, color=["#4C72B0", "#55A868", "#C44E52"], width=0.4)
ax.set_ylim(80, 100)
ax.set_xlabel("Train / Test Split")
ax.set_ylabel("Accuracy (%)")
ax.set_title("Accuracy vs. Test Size")
for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
            f"{acc:.2f}%", ha="center", va="bottom", fontsize=10)
plt.tight_layout()
plt.savefig("split_comparison.png", dpi=150)
plt.show()
print("  Split comparison chart saved as split_comparison.png")
