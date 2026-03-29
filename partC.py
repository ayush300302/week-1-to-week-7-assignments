# Week 05 | Day 27 AM — Part C: Correlation Interpretation
# ZeptoFresh EDA Case Study
# Student: Ayush Patil | PG Diploma AI-ML & Agentic AI Engineering | IIT Gandhinagar

"""
Given:
  delivery_time_mins and refund_issued → r = +0.74

Product Manager's claim:
  "Late deliveries cause refunds. So solving delay will eliminate refunds."

Tasks:
  1. Identify the logical flaw in the PM's conclusion
  2. Explain what correlation actually indicates
  3. Name at least two possible confounders
"""

import numpy as np

print("=" * 60)
print("PART C — CORRELATION INTERPRETATION")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. Logical flaw in the PM's conclusion
# ─────────────────────────────────────────────
print("""
[C1] What is Logically Incorrect About the Conclusion?
─────────────────────────────────────────────────────────

  PM's claim: "Late deliveries CAUSE refunds. Solving delay will ELIMINATE refunds."

  Flaw 1 — Correlation ≠ Causation:
    A correlation coefficient (r = +0.74) measures the STRENGTH and
    DIRECTION of a linear association between two variables.
    It does NOT establish that one variable causes the other.
    The fact that delivery time and refunds move together does not
    prove that delivery time drives refunds.

  Flaw 2 — Reverse Causality is possible:
    It is equally valid to argue that orders prone to refunds
    (damaged items, wrong products, quality issues) may also
    coincidentally involve longer delivery times — not because
    delay causes the refund, but because both stem from
    the same underlying hub/operational problems.

  Flaw 3 — "Eliminate" is an overstatement:
    Even if delay is a contributing factor, removing it cannot
    ELIMINATE refunds entirely, because refunds have multiple
    independent causes (product quality, wrong items delivered,
    app errors, payment issues, etc.).

  Flaw 4 — Confounding variables are ignored:
    A third variable (e.g., hub operational quality, rain) could
    independently cause BOTH longer delivery times AND more refunds,
    creating a spurious correlation between the two.
""")


# ─────────────────────────────────────────────
# 2. What does r = +0.74 actually indicate?
# ─────────────────────────────────────────────
print("""
[C2] What Correlation Actually Indicates
─────────────────────────────────────────────────────────

  r = +0.74 means:

  • There is a STRONG POSITIVE LINEAR ASSOCIATION between
    delivery_time_mins and refund_issued.

  • As delivery time increases, the probability/count of
    refunds tends to increase as well — but this is purely
    a statistical co-movement.

  • The coefficient of determination r² = 0.74² ≈ 0.55,
    meaning ~55% of the variance in refund_issued is
    'explained' (linearly associated with) delivery_time_mins.
    The remaining ~45% is explained by other factors.

  • It does NOT tell us:
      – Which variable comes first (temporal order)
      – Whether the relationship is causal
      – Whether controlling for other variables would weaken
        or strengthen this relationship
""")


# ─────────────────────────────────────────────
# 3. Possible Confounders
# ─────────────────────────────────────────────
print("""
[C3] Two (or More) Possible Confounders
─────────────────────────────────────────────────────────

  A confounder is a variable that independently influences BOTH
  delivery_time_mins AND refund_issued, creating the illusion of
  a direct causal link between them.

  Confounder 1 — rain_flag (r with delivery_time = +0.48):
    Rainy weather simultaneously:
      → Slows down riders (longer delivery time)
      → Increases damage to perishable/fresh food orders (more refunds)
    So rain causes BOTH delays AND refunds — without delays directly
    causing the refunds.

  Confounder 2 — Hub Operational Quality / hub_id:
    Poorly managed micro-fulfillment hubs may:
      → Pack orders incorrectly or slowly (longer prep + delivery time)
      → Ship wrong/damaged items (more refunds issued)
    Both effects originate from the same root cause (bad hub ops),
    not from delivery time driving refunds.

  Confounder 3 — order_category (Fresh Food / Medicines):
    Time-sensitive categories like Fresh Food or Medicines:
      → Are more likely to require fast delivery (higher urgency)
      → Have stricter quality expectations → more refunds if subpar
      → May also take longer to prepare (prep_time_mins)
    Category complexity drives both metrics simultaneously.

  Confounder 4 — order_value_Rs:
    High-value orders:
      → May involve more items (longer packing time)
      → Customers are more likely to request a refund for any issue
    Order value independently affects both delivery time and refund
    likelihood.
""")

# ─────────────────────────────────────────────
# Demonstrate correlation with a synthetic example
# ─────────────────────────────────────────────
print("[Demonstration] Synthetic correlation to illustrate confounding")
print("─────────────────────────────────────────────────────────────────")

np.random.seed(0)
n = 500

# Confounder: rain (0 or 1)
rain = np.random.binomial(1, 0.3, n)

# delivery_time driven by rain + noise
delivery_time = 14 + 8 * rain + np.random.normal(0, 3, n)

# refund driven by rain + noise (NOT by delivery_time directly)
refund = (rain * 0.5 + np.random.normal(0, 0.3, n)) > 0.4
refund = refund.astype(int)

r = np.corrcoef(delivery_time, refund)[0, 1]
print(f"\n  Simulated r(delivery_time, refund) = {r:.2f}")
print(f"  (Rain was the true confounder driving both variables)")
print(f"  → Even though delivery_time did NOT directly cause refunds,")
print(f"    correlation appears strong ({r:.2f}) due to rain as a common cause.")

print("\n[Part C Complete]")
