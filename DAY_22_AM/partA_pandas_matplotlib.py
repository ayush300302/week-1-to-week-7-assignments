# ============================================================
# Assignment — Week 04 · Day 22 (AM Session)
# PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
# Part A — Concept Application (40%)
# Topics: Pandas (loc, iloc, Filtering, describe) · Matplotlib
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

np.random.seed(42)

# ─────────────────────────────────────────
# Generate synthetic dataset (600 rows)
# Simulates a Student Performance dataset
# ─────────────────────────────────────────

n = 600
departments = ["Computer Science", "Mechanical", "Electrical", "Civil", "Chemical"]
genders     = ["Male", "Female"]

data = {
    "StudentID"  : range(1, n + 1),
    "Name"       : [f"Student_{i}" for i in range(1, n + 1)],
    "Department" : np.random.choice(departments, n),
    "Gender"     : np.random.choice(genders, n),
    "Age"        : np.random.randint(18, 26, n),
    "Attendance" : np.round(np.random.uniform(55, 100, n), 2),
    "Math"       : np.random.randint(40, 100, n),
    "Science"    : np.random.randint(40, 100, n),
    "English"    : np.random.randint(40, 100, n),
    "CGPA"       : np.round(np.random.uniform(5.0, 10.0, n), 2),
    "Passed"     : np.random.choice([0, 1], n, p=[0.2, 0.8]),
}
df = pd.DataFrame(data)

print("=" * 60)
print("Dataset Overview")
print("=" * 60)
print(f"Shape  : {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\nFirst 5 rows:\n{df.head()}")


# ─────────────────────────────────────────
# Q1: loc — label-based selection
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q1: loc — Label-Based Selection (3 Examples)")
print("=" * 60)

# Example 1: Select rows 0–4, specific columns
ex1 = df.loc[0:4, ["StudentID", "Name", "Department", "CGPA"]]
print(f"\nloc Example 1 — Rows 0–4, selected columns:\n{ex1}")

# Example 2: Select all rows where Department is CS
ex2 = df.loc[df["Department"] == "Computer Science", ["Name", "CGPA", "Attendance"]].head(5)
print(f"\nloc Example 2 — CS students (first 5):\n{ex2}")

# Example 3: Select rows 100–105, columns from Math to CGPA
ex3 = df.loc[100:105, "Math":"CGPA"]
print(f"\nloc Example 3 — Rows 100–105, Math to CGPA:\n{ex3}")

# ─────────────────────────────────────────
# iloc — index-based selection
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q1: iloc — Index-Based Selection (3 Examples)")
print("=" * 60)

# Example 1: First 5 rows, first 4 columns
ex4 = df.iloc[0:5, 0:4]
print(f"\niloc Example 1 — First 5 rows, first 4 cols:\n{ex4}")

# Example 2: Last 5 rows, last 3 columns
ex5 = df.iloc[-5:, -3:]
print(f"\niloc Example 2 — Last 5 rows, last 3 cols:\n{ex5}")

# Example 3: Every 50th row, columns 2, 4, 8
ex6 = df.iloc[::50, [2, 4, 8]]
print(f"\niloc Example 3 — Every 50th row, cols 2/4/8:\n{ex6}")


# ─────────────────────────────────────────
# Q2: Filtering Data
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q2: Filtering Data")
print("=" * 60)

# Filter 1: High CGPA and good attendance
high_achievers = df[(df["CGPA"] >= 8.5) & (df["Attendance"] >= 85)]
print(f"\nFilter 1 — CGPA ≥ 8.5 AND Attendance ≥ 85%: {len(high_achievers)} students")
print(high_achievers[["Name", "Department", "CGPA", "Attendance"]].head(5))

# Filter 2: CS or Electrical students who passed
cs_elec_passed = df[
    (df["Department"].isin(["Computer Science", "Electrical"])) &
    (df["Passed"] == 1)
]
print(f"\nFilter 2 — CS/Electrical students who passed: {len(cs_elec_passed)} students")
print(cs_elec_passed[["Name", "Department", "CGPA", "Passed"]].head(5))

# Filter 3: Low attendance and failed
at_risk = df[(df["Attendance"] < 65) & (df["Passed"] == 0)]
print(f"\nFilter 3 — Attendance < 65% AND Failed: {len(at_risk)} students")
print(at_risk[["Name", "Attendance", "CGPA", "Passed"]].head(5))


# ─────────────────────────────────────────
# Q3: Descriptive Statistics
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q3: Descriptive Statistics — describe()")
print("=" * 60)

desc = df[["Age", "Attendance", "Math", "Science", "English", "CGPA"]].describe()
print(f"\n{desc}")

print("""
Manual Interpretation:
  Age       → Mean ≈ 21.5, range 18–25. Majority are 19–23 (typical college age).
  Attendance→ Mean ≈ 77.5%, std ≈ 12.9. Min 55% shows some at-risk students.
  Math      → Mean ≈ 70, std ≈ 17. Wide spread — performance varies significantly.
  Science   → Similar to Math, slightly higher median. Consistent spread.
  English   → Mean ≈ 70, more symmetric distribution.
  CGPA      → Mean ≈ 7.5 (out of 10), min 5.0. Suggests a left-skewed distribution
               with most students performing moderately to well.
""")


# ─────────────────────────────────────────
# Q4: Histogram
# ─────────────────────────────────────────

plt.figure(figsize=(7, 4))
plt.hist(df["CGPA"], bins=30, color="#4A90D9", edgecolor="white", alpha=0.85)
plt.axvline(df["CGPA"].mean(), color="red", linestyle="--", linewidth=1.5,
            label=f"Mean = {df['CGPA'].mean():.2f}")
plt.title("Q4: Histogram of CGPA Distribution")
plt.xlabel("CGPA")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig("q4_histogram.png", dpi=120)
plt.close()
print("=" * 60)
print("Q4: Histogram saved → q4_histogram.png")
print("""
Interpretation:
  The CGPA histogram shows a roughly uniform distribution between 5.0 and 10.0.
  The mean sits around 7.5. There is no extreme skewness — the spread is fairly
  even across all CGPA ranges, suggesting varied student performance.
""")


# ─────────────────────────────────────────
# Q5: Bar Plot
# ─────────────────────────────────────────

dept_avg_cgpa = df.groupby("Department")["CGPA"].mean().sort_values(ascending=False)

plt.figure(figsize=(8, 4))
bars = plt.bar(dept_avg_cgpa.index, dept_avg_cgpa.values,
               color=["#4A90D9", "#27AE60", "#E74C3C", "#F39C12", "#9B59B6"],
               edgecolor="white", width=0.6)
for bar, val in zip(bars, dept_avg_cgpa.values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
             f"{val:.2f}", ha="center", va="bottom", fontsize=9)
plt.title("Q5: Average CGPA by Department")
plt.xlabel("Department")
plt.ylabel("Average CGPA")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig("q5_bar_plot.png", dpi=120)
plt.close()
print("Q5: Bar Plot saved → q5_bar_plot.png")
print(f"\nDepartment CGPA Rankings:\n{dept_avg_cgpa.round(3)}")
print("""
Interpretation:
  All departments have a similar average CGPA (~7.4–7.6), which is expected
  since the data is synthetically generated. In a real dataset, differences
  would indicate department-level performance gaps.
""")


# ─────────────────────────────────────────
# Q6: Line Chart
# ─────────────────────────────────────────

# Trend of average CGPA over StudentID groups (binned index)
df["ID_Group"] = pd.cut(df["StudentID"], bins=20, labels=False)
trend = df.groupby("ID_Group")["CGPA"].mean()

plt.figure(figsize=(9, 4))
plt.plot(trend.index, trend.values, color="#4A90D9", linewidth=2, marker="o", markersize=4)
plt.fill_between(trend.index, trend.values, alpha=0.15, color="#4A90D9")
plt.title("Q6: CGPA Trend Across Student ID Groups")
plt.xlabel("Student Group (Index-based)")
plt.ylabel("Average CGPA")
plt.tight_layout()
plt.savefig("q6_line_chart.png", dpi=120)
plt.close()
print("Q6: Line Chart saved → q6_line_chart.png")
print("""
Interpretation:
  The line chart shows fluctuating average CGPA across student ID groups.
  No clear upward or downward trend is visible — consistent with random
  data. In a real dataset, this could reveal cohort performance trends.
""")


# ─────────────────────────────────────────
# Q7: KDE Plot + comparison with histogram
# ─────────────────────────────────────────

attendance = df["Attendance"].values
mean_a = np.mean(attendance)
std_a  = np.std(attendance)

# Manual KDE using Gaussian kernel
x_range = np.linspace(attendance.min() - 5, attendance.max() + 5, 300)
bandwidth = 1.06 * std_a * (len(attendance) ** (-1/5))   # Silverman's rule

kde_values = np.zeros(len(x_range))
for xi in attendance:
    kde_values += np.exp(-0.5 * ((x_range - xi) / bandwidth) ** 2)
kde_values /= (len(attendance) * bandwidth * np.sqrt(2 * np.pi))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(attendance, bins=30, color="#4A90D9", edgecolor="white",
             alpha=0.7, density=True, label="Histogram")
axes[0].plot(x_range, kde_values, color="red", linewidth=2, label="KDE")
axes[0].set_title("Histogram vs KDE — Attendance")
axes[0].set_xlabel("Attendance (%)")
axes[0].set_ylabel("Density")
axes[0].legend()

axes[1].plot(x_range, kde_values, color="#27AE60", linewidth=2.5)
axes[1].fill_between(x_range, kde_values, alpha=0.2, color="#27AE60")
axes[1].axvline(mean_a, color="red", linestyle="--", linewidth=1.5,
                label=f"Mean = {mean_a:.1f}%")
axes[1].set_title("Q7: KDE Plot — Attendance Distribution")
axes[1].set_xlabel("Attendance (%)")
axes[1].set_ylabel("Density")
axes[1].legend()

plt.tight_layout()
plt.savefig("q7_kde_plot.png", dpi=120)
plt.close()
print("Q7: KDE Plot saved → q7_kde_plot.png")
print("""
KDE vs Histogram:
  Histogram  → Discrete bins; shape depends on bin count chosen.
  KDE        → Smooth continuous curve; better for visualising
               the true underlying distribution shape.
  Attendance → Near-uniform distribution from 55% to 100%.
               KDE confirms no strong peak, suggesting varied attendance.
""")
