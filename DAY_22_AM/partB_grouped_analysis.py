# ============================================================
# Assignment — Week 04 · Day 22 (AM Session)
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
departments = ["Computer Science", "Mechanical", "Electrical", "Civil", "Chemical"]
genders     = ["Male", "Female"]

data = {
    "StudentID"  : range(1, n + 1),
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


# ─────────────────────────────────────────
# B1: Grouped Analysis
# Group by Department → compute mean values
# ─────────────────────────────────────────

print("=" * 60)
print("B1: Grouped Analysis — Department-wise Mean Values")
print("=" * 60)

grouped = df.groupby("Department")[["Attendance", "Math", "Science", "English", "CGPA"]].mean().round(2)
print(f"\n{grouped}")

# Also group by Gender
gender_grouped = df.groupby("Gender")[["CGPA", "Attendance", "Math"]].mean().round(2)
print(f"\nGender-wise Mean:\n{gender_grouped}")


# ─────────────────────────────────────────
# B2: Visualize grouped results — Bar plot
# ─────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Department vs CGPA
cgpa_by_dept = grouped["CGPA"].sort_values(ascending=False)
colors = ["#4A90D9", "#27AE60", "#E74C3C", "#F39C12", "#9B59B6"]
bars = axes[0].bar(cgpa_by_dept.index, cgpa_by_dept.values, color=colors,
                   edgecolor="white", width=0.6)
for bar, val in zip(bars, cgpa_by_dept.values):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                 f"{val:.2f}", ha="center", va="bottom", fontsize=9)
axes[0].set_title("B2: Average CGPA by Department")
axes[0].set_xlabel("Department")
axes[0].set_ylabel("Mean CGPA")
axes[0].tick_params(axis="x", rotation=15)

# Department vs Attendance
att_by_dept = grouped["Attendance"].sort_values(ascending=False)
bars2 = axes[1].bar(att_by_dept.index, att_by_dept.values,
                    color=["#2ECC71", "#3498DB", "#E67E22", "#E74C3C", "#8E44AD"],
                    edgecolor="white", width=0.6)
for bar, val in zip(bars2, att_by_dept.values):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                 f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
axes[1].set_title("B2: Average Attendance by Department")
axes[1].set_xlabel("Department")
axes[1].set_ylabel("Mean Attendance (%)")
axes[1].tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig("b2_grouped_bar_plots.png", dpi=120)
plt.close()
print("\nB2: Grouped bar plots saved → b2_grouped_bar_plots.png")


# ─────────────────────────────────────────
# B3: Compare two numerical features
# Math vs Science — KDE + Line comparison
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("B3: Math vs Science — KDE & Line Comparison")
print("=" * 60)

def compute_kde(data, x_range, bandwidth=None):
    std = np.std(data)
    if bandwidth is None:
        bandwidth = 1.06 * std * (len(data) ** (-1/5))
    kde = np.zeros(len(x_range))
    for xi in data:
        kde += np.exp(-0.5 * ((x_range - xi) / bandwidth) ** 2)
    kde /= (len(data) * bandwidth * np.sqrt(2 * np.pi))
    return kde

x_range = np.linspace(35, 105, 300)
kde_math    = compute_kde(df["Math"].values, x_range)
kde_science = compute_kde(df["Science"].values, x_range)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# KDE comparison
axes[0].plot(x_range, kde_math,    color="#4A90D9", linewidth=2.5, label="Math")
axes[0].plot(x_range, kde_science, color="#E74C3C", linewidth=2.5, label="Science")
axes[0].fill_between(x_range, kde_math,    alpha=0.15, color="#4A90D9")
axes[0].fill_between(x_range, kde_science, alpha=0.15, color="#E74C3C")
axes[0].axvline(df["Math"].mean(),    color="#4A90D9", linestyle="--", linewidth=1.2,
                label=f"Math mean={df['Math'].mean():.1f}")
axes[0].axvline(df["Science"].mean(), color="#E74C3C", linestyle="--", linewidth=1.2,
                label=f"Sci mean={df['Science'].mean():.1f}")
axes[0].set_title("B3: KDE — Math vs Science Scores")
axes[0].set_xlabel("Score")
axes[0].set_ylabel("Density")
axes[0].legend(fontsize=8)

# Line chart: rolling average Math vs Science by student index
window = 20
math_roll = pd.Series(df["Math"].values).rolling(window).mean()
sci_roll  = pd.Series(df["Science"].values).rolling(window).mean()

axes[1].plot(math_roll, color="#4A90D9", linewidth=1.8, label="Math (rolling avg)")
axes[1].plot(sci_roll,  color="#E74C3C", linewidth=1.8, label="Science (rolling avg)")
axes[1].set_title("B3: Rolling Average — Math vs Science")
axes[1].set_xlabel("Student Index")
axes[1].set_ylabel("Score (Rolling Mean, window=20)")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("b3_math_vs_science.png", dpi=120)
plt.close()
print("B3: Math vs Science comparison saved → b3_math_vs_science.png")

print(f"\nMath    → Mean: {df['Math'].mean():.2f}  Std: {df['Math'].std():.2f}")
print(f"Science → Mean: {df['Science'].mean():.2f}  Std: {df['Science'].std():.2f}")

print("""
Insights from Visualizations:
  1. Department Analysis (B2):
     → All departments show very similar mean CGPA (~7.4–7.6) and attendance
       (~77%). In real data, significant gaps here would indicate where
       academic support is most needed.

  2. Math vs Science (B3 KDE):
     → Both subjects have nearly identical distributions — broad and uniform
       across 40–100. No subject is systematically harder than the other.
     → The overlapping KDE curves confirm similar difficulty levels.

  3. Rolling Average Line Chart (B3):
     → The rolling average smooths out noise and shows no trending improvement
       or decline across student IDs — scores are randomly distributed.
     → In a real longitudinal dataset, this chart could reveal whether
       performance improves over time (e.g., semester-on-semester).
""")
