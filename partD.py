# Week 05 | Day 27 AM — Part D: Bimodal Pattern in Tier-1 Cities
# ZeptoFresh EDA Case Study
# Student: Ayush Patil | PG Diploma AI-ML & Agentic AI Engineering | IIT Gandhinagar

"""
Observation:
  In Mumbai and Bangalore hubs:
    delivery_time_mins shows a BIMODAL distribution:
      Peak 1 at 12–14 minutes
      Peak 2 at 28–32 minutes
  In smaller cities: distribution is unimodal.

Tasks:
  1. What operational reasons explain this bimodal pattern?
  2. Why must this be addressed before modeling?
  3. What modeling mistake might occur if ignored?
"""

import numpy as np

print("=" * 60)
print("PART D — BIMODAL PATTERN IN TIER-1 CITIES")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. Operational Reasons for the Bimodal Pattern
# ─────────────────────────────────────────────
print("""
[D1] Operational Reasons for the Bimodal Pattern
─────────────────────────────────────────────────────────

  Peak 1 (12–14 mins) — "Fast Deliveries":
  ------------------------------------------
  These represent optimal-condition deliveries:
    • Orders placed by customers who live close to a hub
      (within 1–1.5 km radius)
    • Orders placed during off-peak hours (low traffic)
    • Simple order categories — Grocery or Bakery
      (short prep time, lightweight items)
    • Experienced riders familiar with the local area
    • Favourable weather (no rain)

  Peak 2 (28–32 mins) — "Slow Deliveries":
  -------------------------------------------
  These represent constrained-condition deliveries:
    • Traffic congestion typical of dense Tier-1 cities
      (Mumbai: local train crossings, Bangalore: IT corridor jams)
    • Peak-hour surge (8–10 AM and 6–9 PM) when road capacity
      saturates and rider availability drops
    • Longer rider distances (>3 km) when nearby hubs run out
      of stock and orders are rerouted to farther hubs
    • Complex orders — Fresh Food / Medicines requiring careful
      packing (longer prep_time_mins)
    • Rain events — rain_flag = 1 (r = +0.48 with delivery_time)

  Why this does NOT appear in smaller cities:
    • Lower traffic density → no secondary "stuck" mode
    • Fewer customers → hubs are rarely over-capacity
    • Less geographic complexity → riders cover zones uniformly
    • Less variability in order mix (mostly grocery)
""")


# ─────────────────────────────────────────────
# 2. Why Must This Be Addressed Before Modeling?
# ─────────────────────────────────────────────
print("""
[D2] Why Must This Be Addressed Before Modeling?
─────────────────────────────────────────────────────────

  Reason 1 — Violates Unimodal Assumptions:
    Most supervised ML algorithms (Logistic Regression, Decision Trees,
    Random Forests) implicitly expect the target or key features to have
    a single, coherent statistical mode. A bimodal distribution signals
    that TWO distinct sub-populations exist in the data. Treating them
    as one leads to a model that fits neither well.

  Reason 2 — Threshold Definition for "Late" is Ambiguous:
    ZeptoFresh's SLA is 15 minutes. With a bimodal distribution, the
    gap between 14 mins (peak 1) and 28 mins (peak 2) means the "late"
    class (>15 or >30 mins?) is poorly defined. The model cannot learn
    a clean decision boundary if the target concept itself is blurry.

  Reason 3 — Feature Importance Will Be Distorted:
    If the bimodal split is driven by a latent variable (e.g., traffic
    zone or hub capacity), but that variable is not in the dataset, the
    model will incorrectly attribute the delay to other correlated
    features (e.g., order_category, is_weekend), producing misleading
    feature importances and unreliable SHAP values.

  Reason 4 — Model Evaluation Metrics Become Unreliable:
    Accuracy, precision, and recall calculated on a mixed bimodal
    population will aggregate two very different groups, making it
    impossible to know if the model genuinely generalises.
""")


# ─────────────────────────────────────────────
# 3. Modeling Mistakes If Bimodality Is Ignored
# ─────────────────────────────────────────────
print("""
[D3] Modeling Mistakes If Bimodality Is Ignored
─────────────────────────────────────────────────────────

  Mistake 1 — Poor Decision Boundary (Logistic Regression):
    Logistic Regression fits a single sigmoid boundary. With bimodal
    delivery times, it will draw the boundary somewhere in the trough
    between 14 and 28 mins — misclassifying a large portion of the
    second (28–32 min) peak, leading to high false-negative rates.

  Mistake 2 — Incorrect Mean Imputation:
    If delivery_time_mins has missing values and the analyst imputes
    with the overall mean (~18.4), this value falls in the TROUGH
    between the two peaks — an area where almost NO real orders exist.
    This introduces synthetic noise into the training data.

  Mistake 3 — Overfitting to the Dominant Peak:
    A model trained without separating the two modes will fit the
    dominant peak (12–14 min) and treat the second peak as "noise"
    or outliers, aggressively mis-predicting the second population.

  Mistake 4 — Ignoring Latent Sub-groups:
    The bimodal pattern almost certainly reflects two latent customer/
    delivery segments. Ignoring this means the model never learns
    that two different operational contexts require different predictions.

  Recommended Fix:
    Option A — Segment the data: train separate models for
               "near-hub" (≤2 km) and "far-hub" (>2 km) deliveries.
    Option B — Add a segment flag feature: create a binary feature
               is_congested_zone = 1 if hub is in Mumbai/Bangalore
               high-traffic zone to explicitly capture the bimodality.
    Option C — Use a mixture model (Gaussian Mixture Model) to
               soft-assign each order to one of the two components
               before modeling.
""")


# ─────────────────────────────────────────────
# Visualise the bimodal shape in ASCII
# ─────────────────────────────────────────────
print("[Demonstration] ASCII representation of bimodal vs unimodal shapes")
print("─────────────────────────────────────────────────────────────────")

np.random.seed(7)
tier1_data = np.concatenate([
    np.random.normal(13, 2, 600),   # Peak 1: fast deliveries
    np.random.normal(30, 3, 400),   # Peak 2: congested deliveries
])
tier1_data = np.clip(tier1_data, 5, 50)

bins = list(range(5, 51, 3))
counts, edges = np.histogram(tier1_data, bins=bins)
max_c = counts.max()

print("\n  Tier-1 City (Mumbai/Bangalore) — Bimodal:")
for i, c in enumerate(counts):
    bar = "█" * int(c / max_c * 30)
    label = f"  {int(edges[i]):>2}–{int(edges[i+1]):<2} min"
    print(f"{label}  |{bar}")

# Unimodal for comparison
small_city = np.random.exponential(scale=8, size=1000) + 8
small_city = np.clip(small_city, 5, 50)
counts2, _ = np.histogram(small_city, bins=bins)
max_c2 = counts2.max()

print("\n  Smaller City — Unimodal:")
for i, c in enumerate(counts2):
    bar = "█" * int(c / max_c2 * 30)
    label = f"  {int(edges[i]):>2}–{int(edges[i+1]):<2} min"
    print(f"{label}  |{bar}")

print("\n[Part D Complete]")
