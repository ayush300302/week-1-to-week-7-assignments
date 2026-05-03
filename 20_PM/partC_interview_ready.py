# ============================================================
# Assignment — Week 04 · Day 20 (PM Session)
# PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
# Part C — Interview Ready (20%)
# ============================================================


# ─────────────────────────────────────────
# Q1: Normal vs Standard Normal — Written
# ─────────────────────────────────────────

print("=" * 60)
print("Q1: Normal vs Standard Normal Distribution")
print("=" * 60)
print("""
Normal Distribution:
  - A bell-shaped, symmetric distribution described by two parameters:
    mean (μ) and standard deviation (σ).
  - Can be centered at any value with any spread.
  - Notation: X ~ N(μ, σ²)
  - Example: Heights of students with mean 170 cm, std 10 cm.

Standard Normal Distribution:
  - A special case of Normal Distribution with μ = 0 and σ = 1.
  - Obtained by applying Z-score transformation to any normal distribution.
  - Notation: Z ~ N(0, 1)
  - Used to compare different normal distributions on a common scale.

Key Difference:
  - Normal: data in original units (cm, marks, salary, etc.)
  - Standard Normal: data in units of standard deviation (dimensionless)
  - Transformation: Z = (X - μ) / σ
  - Both have the same bell-curve shape — only the x-axis scale differs.
""")


# ─────────────────────────────────────────
# Q2 (Coding): z_score function
# ─────────────────────────────────────────

print("=" * 60)
print("Q2: Z-Score Function Implementation")
print("=" * 60)


def z_score(x, mean, std):
    """
    Compute the Z-score (standardized value) of x.

    Formula: Z = (x - mean) / std

    Args:
        x    : individual data point (or list of data points)
        mean : population/sample mean
        std  : population/sample standard deviation

    Returns:
        Z-score as float, or list of Z-scores if x is a list
    """
    if isinstance(x, list):
        return [(val - mean) / std for val in x]
    return (x - mean) / std


# Apply on a dataset
marks_dataset = [55, 62, 70, 74, 78, 80, 85, 88, 91, 95]

# Compute mean and std manually
total = 0
for m in marks_dataset:
    total += m
mean_marks = total / len(marks_dataset)

total_sq = 0
for m in marks_dataset:
    total_sq += (m - mean_marks) ** 2
var_marks = total_sq / len(marks_dataset)
std_marks = var_marks ** 0.5

print(f"Dataset  : {marks_dataset}")
print(f"Mean     : {mean_marks:.2f}")
print(f"Std Dev  : {std_marks:.2f}")
print()

z_scores = z_score(marks_dataset, mean_marks, std_marks)
print(f"{'Mark':<10} {'Z-Score':<12} {'Interpretation'}")
print("-" * 45)
for mark, z in zip(marks_dataset, z_scores):
    if z > 1:
        label = "Above average"
    elif z < -1:
        label = "Below average"
    else:
        label = "Near average"
    print(f"{mark:<10} {z:< 12.4f} {label}")

# Single value Z-score
print(f"\nZ-score of single mark 88: {z_score(88, mean_marks, std_marks):.4f}")


# ─────────────────────────────────────────
# Q3: Hypothesis Testing — Written Answer
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q3: Hypothesis Testing — Conceptual Explanation")
print("=" * 60)
print("""
What is Hypothesis Testing?
────────────────────────────
Hypothesis testing is a statistical method used to make decisions
or draw conclusions about a population based on sample data.
It helps us determine whether an observed result is statistically
significant or could have happened by random chance.

Key Concepts:
─────────────

1. Null Hypothesis (H₀):
   - The default assumption — "nothing special is happening."
   - Example: "The average student marks = 70" (H₀: μ = 70)
   - We try to find evidence to REJECT this hypothesis.
   - If we can't reject it, we simply "fail to reject" — not prove it's true.

2. Alternative Hypothesis (H₁ or Hₐ):
   - What we suspect might be true if H₀ is false.
   - Example: "The average student marks ≠ 70" (H₁: μ ≠ 70)
   - Can be one-tailed (>, <) or two-tailed (≠).

3. p-value:
   - The probability of observing results as extreme as the sample,
     assuming H₀ is true.
   - Small p-value → strong evidence against H₀.
   - Rule: if p-value < α → Reject H₀.
   - Example: p = 0.03 at α = 0.05 → Reject H₀.

4. Significance Level (α):
   - A threshold we set BEFORE the test (commonly 0.05 = 5%).
   - Represents the probability of making a Type I error
     (rejecting H₀ when it is actually true — a false positive).
   - At α = 0.05, we accept a 5% risk of being wrong.
   - Lower α (0.01) = stricter test; Higher α (0.10) = more lenient.

Summary Flow:
  State H₀ and H₁ → Set α → Compute test statistic → Compare with
  critical value (or p-value) → Make decision → Interpret in context.
""")
