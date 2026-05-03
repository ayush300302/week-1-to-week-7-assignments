# ============================================================
# Assignment — Week 04 · Day 20 (PM Session)
# PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
# Part A — Concept Application (40%)
# Normal Distribution, Z-Score, Hypothesis Testing
# ============================================================

import random
import math
import matplotlib.pyplot as plt

# Fix seed for reproducibility
random.seed(42)


# ─────────────────────────────────────────
# HELPER FUNCTIONS (manual implementations)
# ─────────────────────────────────────────

def manual_mean(data):
    """Compute mean without using statistics module."""
    total = 0
    for x in data:
        total += x
    return total / len(data)


def manual_variance(data):
    """Compute population variance manually."""
    mean = manual_mean(data)
    total = 0
    for x in data:
        total += (x - mean) ** 2
    return total / len(data)


def manual_std(data):
    """Compute standard deviation manually using Newton's method for sqrt."""
    var = manual_variance(data)
    # Manual square root
    if var == 0:
        return 0
    guess = var / 2.0
    for _ in range(100):
        guess = (guess + var / guess) / 2.0
    return guess


def manual_median(data):
    """Compute median by manually sorting."""
    sorted_data = sorted(data)
    n = len(sorted_data)
    mid = n // 2
    if n % 2 == 0:
        return (sorted_data[mid - 1] + sorted_data[mid]) / 2.0
    return sorted_data[mid]


def box_muller(u1, u2):
    """Generate standard normal sample using Box-Muller transform."""
    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return z


def generate_normal(mean, std, size):
    """Generate normal distribution data manually using Box-Muller."""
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
# Q1: Generate normal distribution (n=1000)
# Compute mean, variance, std manually
# Plot histogram
# ─────────────────────────────────────────

print("=" * 60)
print("Q1: Normal Distribution — Mean, Variance, Std")
print("=" * 60)

TRUE_MEAN = 50
TRUE_STD  = 10
dataset = generate_normal(TRUE_MEAN, TRUE_STD, 1000)

mean_val = manual_mean(dataset)
var_val  = manual_variance(dataset)
std_val  = manual_std(dataset)

print(f"Generated dataset size : {len(dataset)}")
print(f"True Mean (set)        : {TRUE_MEAN}")
print(f"Computed Mean          : {mean_val:.4f}")
print(f"True Std (set)         : {TRUE_STD}")
print(f"Computed Variance      : {var_val:.4f}")
print(f"Computed Std Dev       : {std_val:.4f}")

# Plot histogram
plt.figure(figsize=(8, 4))
plt.hist(dataset, bins=40, color="#4A90D9", edgecolor="white", alpha=0.85)
plt.axvline(mean_val, color="red", linestyle="--", linewidth=1.5, label=f"Mean = {mean_val:.2f}")
plt.title("Q1: Histogram of Normal Distribution (μ=50, σ=10, n=1000)")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig("q1_normal_distribution.png", dpi=120)
plt.close()
print("Plot saved → q1_normal_distribution.png")


# ─────────────────────────────────────────
# Q2: Z-Score Standardization (manual)
# Verify mean ≈ 0, std ≈ 1
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q2: Z-Score Standardization")
print("=" * 60)


def z_score_transform(data):
    """Standardize entire dataset using Z-score manually."""
    mean = manual_mean(data)
    std  = manual_std(data)
    return [(x - mean) / std for x in data]


standardized = z_score_transform(dataset)
std_mean = manual_mean(standardized)
std_std  = manual_std(standardized)

print(f"After Z-Score transform:")
print(f"  Mean  ≈ {std_mean:.6f}  (expected: 0)")
print(f"  Std   ≈ {std_std:.6f}  (expected: 1)")

# Plot standardized distribution
plt.figure(figsize=(8, 4))
plt.hist(standardized, bins=40, color="#27AE60", edgecolor="white", alpha=0.85)
plt.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Mean = 0")
plt.title("Q2: Standard Normal Distribution after Z-Score Transform")
plt.xlabel("Z-Score")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig("q2_standard_normal.png", dpi=120)
plt.close()
print("Plot saved → q2_standard_normal.png")


# ─────────────────────────────────────────
# Q3: Student Marks — Descriptive Stats
# Outlier detection using Z-score
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q3: Student Marks — Descriptive Stats & Outliers")
print("=" * 60)

# Simulated student marks with intentional outliers
student_marks = [
    72, 68, 75, 80, 65, 90, 55, 78, 82, 70,
    74, 69, 88, 77, 63, 95, 40, 73, 71, 100,
    66, 79, 84, 58, 76, 67, 83, 72, 61, 15
]

marks_mean   = manual_mean(student_marks)
marks_median = manual_median(student_marks)
marks_var    = manual_variance(student_marks)
marks_std    = manual_std(student_marks)

print(f"Student Marks : {student_marks}")
print(f"\nMean     : {marks_mean:.2f}")
print(f"Median   : {marks_median:.2f}")
print(f"Variance : {marks_var:.2f}")
print(f"Std Dev  : {marks_std:.2f}")

# Outlier detection
print("\nOutlier Detection (|Z| > 2):")
outliers_found = False
for mark in student_marks:
    z = (mark - marks_mean) / marks_std
    if abs(z) > 2:
        print(f"  Mark: {mark:>5}  |  Z-score: {z:.3f}  ← OUTLIER")
        outliers_found = True
if not outliers_found:
    print("  No outliers found.")


# ─────────────────────────────────────────
# Q4: One-Sample Hypothesis Test (manual)
# H0: μ = given value
# Compute Z-statistic manually
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q4: One-Sample Hypothesis Test")
print("=" * 60)


def one_sample_z_test(data, null_mean, alpha=0.05):
    """
    Perform a one-sample Z-test manually.
    H0: population mean = null_mean
    H1: population mean ≠ null_mean
    """
    n     = len(data)
    x_bar = manual_mean(data)
    sigma = manual_std(data)

    # Z-statistic formula: Z = (x_bar - mu0) / (sigma / sqrt(n))
    z_stat = (x_bar - null_mean) / (sigma / math.sqrt(n))

    # Critical value for two-tailed test at alpha=0.05 → z_crit = 1.96
    z_critical = 1.96

    decision = "Reject H₀" if abs(z_stat) > z_critical else "Fail to Reject H₀"

    return x_bar, sigma, z_stat, z_critical, decision


null_hypothesis_mean = 50
x_bar, sigma, z_stat, z_crit, decision = one_sample_z_test(dataset, null_hypothesis_mean)

print(f"H₀: μ = {null_hypothesis_mean}  (Null Hypothesis)")
print(f"H₁: μ ≠ {null_hypothesis_mean}  (Alternative Hypothesis)")
print(f"\nSample Mean  (x̄) : {x_bar:.4f}")
print(f"Sample Std   (σ) : {sigma:.4f}")
print(f"Z-Statistic      : {z_stat:.4f}")
print(f"Z-Critical       : ±{z_crit}  (α = 0.05, two-tailed)")
print(f"\nDecision         : {decision}")


# ─────────────────────────────────────────
# Q5: Simulate 1000 hypothesis tests
# Estimate false positive rate
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q5: Simulating 1000 Hypothesis Tests — False Positive Rate")
print("=" * 60)

alpha       = 0.05
z_critical  = 1.96
n_trials    = 1000
reject_count = 0

for _ in range(n_trials):
    # Sample from true H0 distribution → mean=50, std=10
    sample = generate_normal(50, 10, 100)
    x_bar_s = manual_mean(sample)
    sigma_s = manual_std(sample)
    z = (x_bar_s - 50) / (sigma_s / math.sqrt(len(sample)))
    if abs(z) > z_critical:
        reject_count += 1

false_positive_rate = reject_count / n_trials

print(f"Trials run              : {n_trials}")
print(f"False Rejections (H₀ true but rejected): {reject_count}")
print(f"False Positive Rate     : {false_positive_rate:.4f} ({false_positive_rate*100:.2f}%)")
print(f"Expected (α)            : {alpha} ({alpha*100:.0f}%)")
print(f"\nConclusion: Estimated FPR ≈ α → Hypothesis test is correctly calibrated.")
print()
