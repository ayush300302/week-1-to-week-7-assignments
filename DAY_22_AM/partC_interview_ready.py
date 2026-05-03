# ============================================================
# Assignment — Week 04 · Day 22 (AM Session)
# PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
# Part C — Interview Ready (20%)
# ============================================================

import pandas as pd
import numpy as np

np.random.seed(42)

# ── Recreate dataset ────────────────────────────────────────
n = 600
data = {
    "StudentID"  : range(1, n + 1),
    "Department" : np.random.choice(["CS", "Mechanical", "Electrical", "Civil", "Chemical"], n),
    "Gender"     : np.random.choice(["Male", "Female"], n),
    "Age"        : np.random.randint(18, 26, n),
    "Attendance" : np.round(np.random.uniform(55, 100, n), 2),
    "Math"       : np.random.randint(40, 100, n),
    "Science"    : np.random.randint(40, 100, n),
    "CGPA"       : np.round(np.random.uniform(5.0, 10.0, n), 2),
    "Passed"     : np.random.choice([0, 1], n, p=[0.2, 0.8]),
}
df = pd.DataFrame(data)


# ─────────────────────────────────────────
# Q1: loc vs iloc — Written Answer
# ─────────────────────────────────────────

print("=" * 60)
print("Q1: Difference Between loc and iloc in Pandas")
print("=" * 60)
print("""
loc — Label-Based Indexing:
  - Selects rows and columns using LABELS (index names or column names).
  - Inclusive on both ends: df.loc[0:5] returns rows 0, 1, 2, 3, 4, AND 5.
  - Works with custom index labels (e.g., string index like "alice").
  - Can use boolean arrays for conditional selection.
  - Syntax: df.loc[row_label, col_label]

iloc — Integer-Position Based Indexing:
  - Selects rows and columns using INTEGER positions (0-based).
  - Exclusive on the right: df.iloc[0:5] returns rows 0, 1, 2, 3, 4 (not 5).
  - Always uses integer indices regardless of the actual index labels.
  - Useful when you know the positional index but not the label.
  - Syntax: df.iloc[row_position, col_position]

Key Differences:
  ┌──────────────┬──────────────────────────┬──────────────────────────┐
  │ Feature      │ loc                      │ iloc                     │
  ├──────────────┼──────────────────────────┼──────────────────────────┤
  │ Basis        │ Label / Name             │ Integer Position         │
  │ End Inclusive│ YES (0:5 → 0,1,2,3,4,5) │ NO  (0:5 → 0,1,2,3,4)   │
  │ Custom Index │ Works naturally          │ Ignores custom index     │
  │ Boolean mask │ Supported                │ Not supported            │
  └──────────────┴──────────────────────────┴──────────────────────────┘

Examples:
  df.loc[0:3, "Math":"CGPA"]     → rows 0–3 (inclusive), col range by name
  df.iloc[0:3, 5:8]              → rows 0–2 (exclusive end), cols 5–7
""")


# ─────────────────────────────────────────
# Q2 (Coding): Filter rows where column
# value is greater than average
# ─────────────────────────────────────────

print("=" * 60)
print("Q2: Filter Rows Where Column Value > Average")
print("=" * 60)


def filter_above_average(df, column):
    """
    Filter rows where the specified column's value
    is greater than the column's mean.

    Args:
        df     : Pandas DataFrame
        column : column name (string)

    Returns:
        Filtered DataFrame
    """
    avg = df[column].mean()
    filtered = df[df[column] > avg]
    return filtered, avg


# Apply on CGPA
cgpa_above_avg, avg_cgpa = filter_above_average(df, "CGPA")
print(f"\nColumn         : CGPA")
print(f"Mean CGPA      : {avg_cgpa:.4f}")
print(f"Total students : {len(df)}")
print(f"Above average  : {len(cgpa_above_avg)} students ({len(cgpa_above_avg)/len(df)*100:.1f}%)")
print(f"\nSample (first 5):\n{cgpa_above_avg[['StudentID', 'Department', 'CGPA']].head()}")

# Apply on Attendance
att_above_avg, avg_att = filter_above_average(df, "Attendance")
print(f"\nColumn         : Attendance")
print(f"Mean Attendance: {avg_att:.4f}%")
print(f"Above average  : {len(att_above_avg)} students")

# Apply on Math
math_above_avg, avg_math = filter_above_average(df, "Math")
print(f"\nColumn         : Math")
print(f"Mean Math Score: {avg_math:.4f}")
print(f"Above average  : {len(math_above_avg)} students")


# ─────────────────────────────────────────
# Q3: Purpose of describe() — Written
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q3: Purpose of describe() and Its Insights")
print("=" * 60)

print(f"\ndescribe() output:\n{df[['Attendance', 'Math', 'CGPA']].describe().round(3)}")

print("""
Purpose of describe():
  describe() generates a quick statistical summary of all numerical columns
  in a DataFrame. It is the fastest way to understand the distribution,
  spread, and scale of your data before deeper analysis.

What insights can we get:

  count → How many non-null values exist. If count < total rows → missing data.

  mean  → Central tendency. High mean in CGPA means students generally
          perform well. Compare mean vs median (50%) to detect skewness.

  std   → Spread of data. High std means values are widely scattered.
          Low std means values cluster near the mean.

  min   → Minimum value in the column. Useful for detecting outliers
          (e.g., CGPA = 0 would be suspicious).

  25%   → First quartile (Q1). 25% of values fall below this.
  50%   → Median. The middle value — robust to outliers unlike mean.
  75%   → Third quartile (Q3). 75% of values fall below this.

  IQR   → Interquartile Range = Q3 - Q1. Values outside
          [Q1 - 1.5×IQR, Q3 + 1.5×IQR] are potential outliers.

  max   → Maximum value. Compare with Q3 to spot extreme outliers.

Example from our dataset:
  CGPA mean ≈ 7.5, median ≈ 7.5 → symmetric distribution, no skew.
  Math std ≈ 17 → wide performance variation across students.
  Attendance min ≈ 55% → some students have dangerously low attendance.
""")
