# Week 05 | Day 27 AM — Part A: Data Quality Diagnosis
# ZeptoFresh EDA Case Study
# Student: Ayush Patil | PG Diploma AI-ML & Agentic AI Engineering | IIT Gandhinagar

"""
From the six observations, four distinct data quality problems are identified.
Each is classified and treated specifically.
"""

import pandas as pd
import numpy as np

# ─────────────────────────────────────────────
# Simulate a small representative sample dataset
# to demonstrate the treatments programmatically
# ─────────────────────────────────────────────
np.random.seed(42)
n = 200

data = {
    "order_id":           range(1, n + 1),
    "delivery_time_mins": np.concatenate([
        np.zeros(5),                          # zero-delivery anomalies
        np.random.exponential(scale=14, size=n - 5)
    ]),
    "order_value_Rs":     np.concatenate([
        [295000],                              # extreme outlier
        np.random.exponential(scale=300, size=n - 1)
    ]),
    "prep_time_mins":     np.concatenate([
        [-6, -3, -1],                          # negative (impossible) values
        np.random.randint(1, 30, size=n - 3).astype(float)
    ]),
    "customer_rating":    np.concatenate([
        [np.nan] * 20,                         # nulls
        [0] * 5,                              # invalid zero ratings
        np.random.uniform(1, 5, size=n - 25)
    ]),
}

df = pd.DataFrame(data)

print("=" * 60)
print("PART A — DATA QUALITY DIAGNOSIS")
print("=" * 60)

# ─────────────────────────────────────────────
# Problem 1: delivery_time_mins = 0
# Classification : Data Entry Error / Structural Issue
# Treatment      : Replace zeros with NaN, then impute with
#                  group median (by hub_id or order_category)
# ─────────────────────────────────────────────
print("\n[Problem 1] delivery_time_mins = 0")
print(f"  Rows with delivery_time = 0 : {(df['delivery_time_mins'] == 0).sum()}")

df['delivery_time_mins'] = df['delivery_time_mins'].replace(0, np.nan)
# Impute with column median as a proxy (in production: group-level median)
median_delivery = df['delivery_time_mins'].median()
df['delivery_time_mins'] = df['delivery_time_mins'].fillna(median_delivery)

print(f"  Treatment : Replaced 0s with NaN → imputed with median ({median_delivery:.2f} mins)")
print(f"  Zeros remaining after treatment : {(df['delivery_time_mins'] == 0).sum()}")


# ─────────────────────────────────────────────
# Problem 2: order_value_Rs = Rs. 2,95,000 (extreme outlier)
# Classification : Outlier
# Treatment      : Cap using IQR-based upper fence (Winsorization)
# ─────────────────────────────────────────────
print("\n[Problem 2] order_value_Rs — extreme outlier (Rs 2,95,000)")
print(f"  Max before treatment : Rs {df['order_value_Rs'].max():,.0f}")

Q1 = df['order_value_Rs'].quantile(0.25)
Q3 = df['order_value_Rs'].quantile(0.75)
IQR = Q3 - Q1
upper_fence = Q3 + 1.5 * IQR

df['order_value_Rs'] = df['order_value_Rs'].clip(upper=upper_fence)

print(f"  IQR upper fence : Rs {upper_fence:,.2f}")
print(f"  Max after Winsorization : Rs {df['order_value_Rs'].max():,.2f}")
print("  Treatment : Capped values above IQR upper fence (Winsorization)")


# ─────────────────────────────────────────────
# Problem 3: prep_time_mins — negative values
# Classification : Data Entry Error (physically impossible)
# Treatment      : Set negative values to NaN, impute with
#                  category-level median prep time
# ─────────────────────────────────────────────
print("\n[Problem 3] prep_time_mins — negative values")
neg_count = (df['prep_time_mins'] < 0).sum()
print(f"  Negative prep_time rows : {neg_count}")

df['prep_time_mins'] = df['prep_time_mins'].apply(lambda x: np.nan if x < 0 else x)
median_prep = df['prep_time_mins'].median()
df['prep_time_mins'] = df['prep_time_mins'].fillna(median_prep)

print(f"  Treatment : Replaced negative values with NaN → imputed with median ({median_prep:.2f} mins)")
print(f"  Negative values remaining : {(df['prep_time_mins'] < 0).sum()}")


# ─────────────────────────────────────────────
# Problem 4: customer_rating — nulls + invalid 0 values
# Classification : Missing Values + Data Entry Error
# Treatment      : Set 0-ratings to NaN (out-of-scale), then
#                  impute all NaNs with forward-fill within
#                  customer segments or overall median
# ─────────────────────────────────────────────
print("\n[Problem 4] customer_rating — nulls and invalid zero ratings")
print(f"  Null ratings   : {df['customer_rating'].isna().sum()}")
print(f"  Zero ratings   : {(df['customer_rating'] == 0).sum()}")

# Replace 0 with NaN (0 is outside the 1–5 scale)
df['customer_rating'] = df['customer_rating'].replace(0, np.nan)
total_invalid = df['customer_rating'].isna().sum()
print(f"  Total NaNs after marking zeros as NaN : {total_invalid}")

# Impute with median of valid ratings
median_rating = df['customer_rating'].median()
df['customer_rating'] = df['customer_rating'].fillna(median_rating)

print(f"  Treatment : Replaced out-of-scale 0s with NaN → imputed with median ({median_rating:.2f})")
print(f"  NaNs remaining : {df['customer_rating'].isna().sum()}")


# ─────────────────────────────────────────────
# Summary Table
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY OF DATA QUALITY ISSUES")
print("=" * 60)

summary = [
    {
        "Column":         "delivery_time_mins",
        "Issue Type":     "Data Entry Error / Structural Issue",
        "Problem":        "214 rows with value = 0 (delivery in 0 mins is impossible)",
        "Treatment":      "Replace 0 with NaN → impute with hub/category-level median",
    },
    {
        "Column":         "order_value_Rs",
        "Issue Type":     "Outlier",
        "Problem":        "Single Bakery order worth Rs 2,95,000 (mean=620, median=310)",
        "Treatment":      "Winsorize: cap values above IQR upper fence (Q3 + 1.5×IQR)",
    },
    {
        "Column":         "prep_time_mins",
        "Issue Type":     "Data Entry Error",
        "Problem":        "Negative prep times (min = -6) — physically impossible",
        "Treatment":      "Set negative values to NaN → impute with category-level median",
    },
    {
        "Column":         "customer_rating",
        "Issue Type":     "Missing Values + Data Entry Error",
        "Problem":        "9,800 nulls and some values = 0 (valid scale is 1–5)",
        "Treatment":      "Replace 0 with NaN → impute missing with segment/overall median",
    },
]

for i, item in enumerate(summary, 1):
    print(f"\n  Issue {i}: {item['Column']}")
    print(f"    Type      : {item['Issue Type']}")
    print(f"    Problem   : {item['Problem']}")
    print(f"    Treatment : {item['Treatment']}")

print("\n[Part A Complete]")
