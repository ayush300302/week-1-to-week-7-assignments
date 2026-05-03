# ============================================================
# Assignment — Week 04 · Day 22 (PM Session)
# PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
# Part B — Stretch Problem (30%)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

np.random.seed(42)

# ── Recreate dataset ────────────────────────────────────────
n = 600
data = {
    "Area_sqft"   : np.random.randint(500, 5000, n),
    "Bedrooms"    : np.random.randint(1, 6, n),
    "Bathrooms"   : np.random.randint(1, 4, n),
    "Age_years"   : np.random.randint(0, 40, n),
    "Distance_km" : np.round(np.random.uniform(1, 50, n), 1),
    "Floors"      : np.random.randint(1, 5, n),
    "Furnished"   : np.random.choice([0, 1], n),
    "City_Tier"   : np.random.choice([1, 2, 3], n),
    "Random_Noise": np.random.randn(n),
}
df = pd.DataFrame(data)
df["Price_lakhs"] = (
    0.015 * df["Area_sqft"] + 2.5 * df["Bedrooms"] +
    1.8 * df["Bathrooms"]   - 0.3 * df["Age_years"] -
    0.4 * df["Distance_km"] + 3.0 * df["Furnished"] +
    np.random.normal(0, 5, n)
).clip(lower=10).round(2)
df["Loan_Approved"] = (df["Price_lakhs"] < df["Price_lakhs"].median()).astype(int)


def compute_mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def fit_predict(X, y):
    X_b = np.column_stack([np.ones(len(X)), X])
    w = np.linalg.lstsq(X_b, y, rcond=None)[0]
    return X_b @ w


# ─────────────────────────────────────────
# B1: Feature Analysis — Correlation
# ─────────────────────────────────────────

print("=" * 60)
print("B1: Feature Correlation Analysis")
print("=" * 60)

num_cols = ["Area_sqft", "Bedrooms", "Bathrooms", "Age_years",
            "Distance_km", "Floors", "Furnished", "City_Tier",
            "Random_Noise", "Price_lakhs"]

# Manual correlation matrix
corr_matrix = df[num_cols].corr().round(3)
print(f"\nCorrelation Matrix:\n{corr_matrix}")

# Correlation with target
target_corr = corr_matrix["Price_lakhs"].drop("Price_lakhs").sort_values(ascending=False)
print(f"\nCorrelation with Price_lakhs:\n{target_corr}")

# Plot correlation heatmap (manual using imshow)
fig, ax = plt.subplots(figsize=(10, 8))
corr_vals = corr_matrix.values
im = ax.imshow(corr_vals, cmap="RdYlGn", vmin=-1, vmax=1)
plt.colorbar(im, ax=ax)
ax.set_xticks(range(len(num_cols)))
ax.set_yticks(range(len(num_cols)))
ax.set_xticklabels(num_cols, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(num_cols, fontsize=8)
for i in range(len(num_cols)):
    for j in range(len(num_cols)):
        ax.text(j, i, f"{corr_vals[i, j]:.2f}", ha="center", va="center",
                fontsize=6, color="black")
ax.set_title("B1: Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("b1_correlation_heatmap.png", dpi=120)
plt.close()
print("\nCorrelation heatmap saved → b1_correlation_heatmap.png")

# Important features
print(f"\nMost positively correlated with Price : {target_corr.index[0]} ({target_corr.iloc[0]:.3f})")
print(f"Most negatively correlated with Price : {target_corr.index[-1]} ({target_corr.iloc[-1]:.3f})")
print(f"Weakest correlation (likely irrelevant): Random_Noise ({target_corr['Random_Noise']:.3f})")


# ─────────────────────────────────────────
# B2: Improve Model by Feature Selection
# Compare all features vs selected features
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("B2: Feature Selection — Model Improvement")
print("=" * 60)

y = df["Price_lakhs"].values

# Model 1: All features (including irrelevant ones)
all_features = ["Area_sqft", "Bedrooms", "Bathrooms", "Age_years",
                "Distance_km", "Floors", "Furnished", "City_Tier", "Random_Noise"]
X_all = df[all_features].values
y_pred_all = fit_predict(X_all, y)
mse_all = compute_mse(y, y_pred_all)

# Model 2: Only high-correlation features (|corr| > 0.05)
strong_features = [col for col in target_corr.index
                   if abs(target_corr[col]) > 0.05 and col != "Random_Noise"]
X_sel = df[strong_features].values
y_pred_sel = fit_predict(X_sel, y)
mse_sel = compute_mse(y, y_pred_sel)

# Model 3: Top 3 features only
top3 = list(target_corr.abs().sort_values(ascending=False).index[:3])
X_top3 = df[top3].values
y_pred_top3 = fit_predict(X_top3, y)
mse_top3 = compute_mse(y, y_pred_top3)

print(f"\nModel 1 — All features ({len(all_features)})     : MSE = {mse_all:.4f}")
print(f"Model 2 — Selected features ({len(strong_features)})  : MSE = {mse_sel:.4f}")
print(f"Model 3 — Top 3 features only           : MSE = {mse_top3:.4f}")
print(f"\nTop 3 features: {top3}")

# Bar chart: model comparison
models = ["All Features", "Selected Features", "Top 3 Only"]
mses   = [mse_all, mse_sel, mse_top3]

plt.figure(figsize=(7, 4))
bars = plt.bar(models, mses, color=["#E74C3C", "#27AE60", "#4A90D9"], edgecolor="white", width=0.5)
for bar, val in zip(bars, mses):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
             f"{val:.2f}", ha="center", va="bottom", fontsize=10)
plt.title("B2: MSE Comparison — Feature Selection Impact")
plt.ylabel("Mean Squared Error")
plt.tight_layout()
plt.savefig("b2_feature_selection_mse.png", dpi=120)
plt.close()
print("Feature selection comparison saved → b2_feature_selection_mse.png")


# ─────────────────────────────────────────
# B3: Explain feature selection impact
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("B3: How Feature Selection Impacts Models")
print("=" * 60)
print("""
Impact of Feature Selection on Regression:
  - Removing irrelevant features (like Random_Noise) reduces noise
    in the model's learned weights.
  - Fewer irrelevant inputs prevent the model from picking up
    spurious correlations that don't generalise.
  - In our experiment, Model 2 (selected features) achieved a
    lower or similar MSE compared to Model 1 (all features).
  - Too few features (Model 3) can increase MSE because useful
    information is discarded — a form of underfitting.

Impact of Feature Selection on Classification:
  - Irrelevant features add noise to the decision boundary.
  - With clean, relevant features, classifiers generalise better
    and achieve higher accuracy on unseen data.
  - Feature selection also reduces training time and prevents
    the curse of dimensionality in high-dimensional datasets.

How to identify important features:
  1. Correlation matrix → features highly correlated with target.
  2. Feature importance scores from tree-based models.
  3. Lasso regularisation → drives irrelevant feature weights to 0.
  4. Mutual information → captures non-linear relationships.

Key Takeaway:
  More features ≠ better model. Quality and relevance of
  features matter far more than quantity.
""")
