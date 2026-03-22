# ============================================================
# Assignment — Week 04 · Day 20 (PM Session)
# PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
# Part B — Stretch Problem (30%)
# ============================================================

import random
import math
import matplotlib.pyplot as plt

random.seed(42)


# ─────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────

def manual_mean(data):
    total = 0
    for x in data:
        total += x
    return total / len(data)


def manual_std(data):
    mean = manual_mean(data)
    total = 0
    for x in data:
        total += (x - mean) ** 2
    var = total / len(data)
    if var == 0:
        return 0
    guess = var / 2.0
    for _ in range(100):
        guess = (guess + var / guess) / 2.0
    return guess


def box_muller(u1, u2):
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def generate_normal(mean, std, size):
    """Generate normally distributed data using Box-Muller transform."""
    data = []
    for _ in range(size // 2):
        u1 = random.random()
        u2 = random.random()
        while u1 == 0:
            u1 = random.random()
        z1 = box_muller(u1, u2)
        z2 = math.sqrt(-2.0 * math.log(u1)) * math.sin(2.0 * math.pi * u2)
        data.append(mean + std * z1)
        data.append(mean + std * z2)
    return data


# ─────────────────────────────────────────
# B1: Normal vs Standard Normal — Plot
# ─────────────────────────────────────────

print("=" * 60)
print("B1: Normal vs Standard Normal Distribution")
print("=" * 60)

normal_data   = generate_normal(mean=70, std=15, size=1000)
standard_data = [(x - manual_mean(normal_data)) / manual_std(normal_data) for x in normal_data]

normal_mean = manual_mean(normal_data)
normal_std  = manual_std(normal_data)
std_mean    = manual_mean(standard_data)
std_std     = manual_std(standard_data)

print(f"Normal Distribution     → Mean: {normal_mean:.2f}, Std: {normal_std:.2f}")
print(f"Standard Normal (Z)     → Mean: {std_mean:.6f}, Std: {std_std:.6f}")

# Side-by-side plot
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(normal_data, bins=40, color="#4A90D9", edgecolor="white", alpha=0.85)
axes[0].axvline(normal_mean, color="red", linestyle="--", linewidth=1.5,
                label=f"μ = {normal_mean:.1f}")
axes[0].set_title("Normal Distribution (μ=70, σ=15)")
axes[0].set_xlabel("Value")
axes[0].set_ylabel("Frequency")
axes[0].legend()

axes[1].hist(standard_data, bins=40, color="#27AE60", edgecolor="white", alpha=0.85)
axes[1].axvline(0, color="red", linestyle="--", linewidth=1.5, label="μ = 0")
axes[1].set_title("Standard Normal Distribution (μ=0, σ=1)")
axes[1].set_xlabel("Z-Score")
axes[1].set_ylabel("Frequency")
axes[1].legend()

plt.suptitle("B1: Normal vs Standard Normal Distribution", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("b1_normal_vs_standard.png", dpi=120)
plt.close()
print("Plot saved → b1_normal_vs_standard.png")

print("""
Explanation:
  Normal Distribution  → Raw data centered around any mean (μ) with any spread (σ).
  Standard Normal      → Transformed data always centered at 0 with std = 1.
  The SHAPE is identical — only the scale of the x-axis changes.
  Standard Normal allows comparison across different datasets.
""")


# ─────────────────────────────────────────
# B2: Two-Group Hypothesis Test
# Compare means of Group A and Group B
# ─────────────────────────────────────────

print("=" * 60)
print("B2: Two-Group Hypothesis Test")
print("=" * 60)

group_a = generate_normal(mean=75, std=10, size=100)   # Higher scores
group_b = generate_normal(mean=68, std=12, size=100)   # Slightly lower

mean_a = manual_mean(group_a)
mean_b = manual_mean(group_b)
std_a  = manual_std(group_a)
std_b  = manual_std(group_b)

print(f"Group A → Mean: {mean_a:.2f}, Std: {std_a:.2f}")
print(f"Group B → Mean: {mean_b:.2f}, Std: {std_b:.2f}")

diff_means = mean_a - mean_b

# Pooled standard error for two groups
n_a = len(group_a)
n_b = len(group_b)
pooled_se = math.sqrt((std_a**2 / n_a) + (std_b**2 / n_b))

# Z-statistic for difference of means
z_two_group = diff_means / pooled_se
z_critical  = 1.96

print(f"\nDifference in Means    : {diff_means:.4f}")
print(f"Pooled Std Error       : {pooled_se:.4f}")
print(f"Z-Statistic            : {z_two_group:.4f}")
print(f"Z-Critical (α=0.05)    : ±{z_critical}")

if abs(z_two_group) > z_critical:
    print("Decision  : Reject H₀ — The two groups have significantly different means.")
else:
    print("Decision  : Fail to Reject H₀ — No significant difference between groups.")

# Plot two groups
plt.figure(figsize=(8, 4))
plt.hist(group_a, bins=30, color="#4A90D9", edgecolor="white", alpha=0.7, label=f"Group A (μ≈{mean_a:.1f})")
plt.hist(group_b, bins=30, color="#E74C3C", edgecolor="white", alpha=0.7, label=f"Group B (μ≈{mean_b:.1f})")
plt.axvline(mean_a, color="#2980B9", linestyle="--", linewidth=1.5)
plt.axvline(mean_b, color="#C0392B", linestyle="--", linewidth=1.5)
plt.title("B2: Two-Group Distribution Comparison")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig("b2_two_group_comparison.png", dpi=120)
plt.close()
print("Plot saved → b2_two_group_comparison.png")


# ─────────────────────────────────────────
# B3: Written Explanations
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("B3: Conceptual Questions")
print("=" * 60)

print("""
Q: When should you standardize data?
─────────────────────────────────────
Standardize data when:
  1. Features have different scales (e.g., age in 0–100, salary in 0–100000).
     Algorithms like KNN, SVM, and neural networks are sensitive to scale.
  2. You want to compare distributions from different sources.
  3. You're applying regularization — it works best on standardized features.
  4. Hypothesis testing requires Z-score computation.

Do NOT standardize when:
  - Working with tree-based models (Decision Trees, Random Forest) that
    are scale-invariant.
  - The magnitude itself carries meaning (e.g., raw financial values).

Q: Why is Z-score important in Machine Learning?
─────────────────────────────────────────────────
  1. Feature Scaling   → Puts all features on the same scale (μ=0, σ=1),
                         ensuring no feature dominates due to large values.
  2. Outlier Detection → Z > 3 or Z < -3 flags extreme data points.
  3. Distance Metrics  → Algorithms like KNN rely on Euclidean distance,
                         which is distorted by unequal scales.
  4. Gradient Descent  → Standardized features lead to faster convergence
                         and more stable training.
  5. Normality Checks  → Helps verify if data follows normal distribution.
""")
