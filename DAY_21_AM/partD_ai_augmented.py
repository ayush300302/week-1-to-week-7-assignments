# ============================================================
# Assignment — Week 04 · Day 21 (AM Session)
# PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
# Part D — AI-Augmented Task (10%)
# ============================================================

import numpy as np

"""
STEP 1 — PROMPT USED:
─────────────────────
"Explain NumPy broadcasting and vectorisation with practical
Python examples."

─────────────────────────────────────────────────────────────
STEP 2 — AI OUTPUT (documented):
─────────────────────────────────────────────────────────────

The AI explained:

Broadcasting:
  NumPy automatically expands smaller arrays to match larger ones
  during operations, without copying data.
  Example given by AI:
      import numpy as np
      matrix = np.array([[1, 2, 3], [4, 5, 6]])   # shape (2,3)
      vector = np.array([10, 20, 30])              # shape (3,)
      result = matrix + vector
      # result: [[11, 22, 33], [14, 25, 36]]

Vectorisation:
  Replacing Python loops with NumPy array operations for speed.
  Example given by AI:
      # Loop version (slow)
      data = [1, 2, 3, 4, 5]
      squared_loop = [x**2 for x in data]

      # Vectorised version (fast)
      data_np = np.array([1, 2, 3, 4, 5])
      squared_np = data_np ** 2

  The AI also showed a timing comparison using time.time() and
  noted NumPy was significantly faster for large arrays.

─────────────────────────────────────────────────────────────
STEP 3 — EVALUATION:
─────────────────────────────────────────────────────────────

✅ Are examples correct?
   YES — Both broadcasting and vectorisation examples are accurate.
   The shapes were compatible (2,3) + (3,) → valid broadcast.
   The squared vectorisation was correct and concise.

✅ Is code efficient and runnable?
   YES — Code runs without errors. The vectorised approach is
   correctly preferred over the list comprehension loop.

⚠️  Limitations noticed:
   1. The AI did not explain WHY broadcasting works (the rules).
      It showed the result but not the dimension-matching logic.
   2. No column-vector broadcasting was demonstrated
      (shape (2,1) vs shape (3,) — a common source of confusion).
   3. The timing comparison used time.time() which can have
      system noise; time.perf_counter() is more accurate.
   4. No mention of when broadcasting FAILS (incompatible shapes).

Overall: Good introductory explanation. Accurate and runnable,
but lacks depth on broadcasting rules and failure cases.
"""

# ─────────────────────────────────────────
# VERIFICATION: Running AI's examples
# + demonstrating a broadcasting failure
# ─────────────────────────────────────────

print("=" * 60)
print("Part D — AI Output Verification")
print("=" * 60)

# Broadcasting example from AI
matrix = np.array([[1, 2, 3], [4, 5, 6]])
vector = np.array([10, 20, 30])
result = matrix + vector

print(f"\nBroadcasting example:")
print(f"  Matrix shape : {matrix.shape}\n{matrix}")
print(f"  Vector shape : {vector.shape}  → {vector}")
print(f"  Result:\n{result}")
print("  ✅ Correct — vector added to each row.")

# Vectorisation example from AI
data_np = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
squared_np = data_np ** 2
print(f"\nVectorisation example:")
print(f"  Input    : {data_np}")
print(f"  Squared  : {squared_np}")
print("  ✅ Correct — element-wise squaring without a loop.")

# Column vector broadcasting (AI missed this)
col_vec = np.array([[10], [20]])  # shape (2,1)
result2 = matrix + col_vec
print(f"\nColumn vector broadcasting (AI missed):")
print(f"  Matrix shape  : {matrix.shape}")
print(f"  ColVec shape  : {col_vec.shape}")
print(f"  Result:\n{result2}")
print("  → Each row gets a different scalar added (row 0 +10, row 1 +20).")

# Broadcasting failure example (AI missed this)
print(f"\nBroadcasting failure example:")
bad_vector = np.array([1, 2])  # shape (2,) — incompatible with (2,3)
try:
    _ = matrix + bad_vector
except ValueError as e:
    print(f"  ❌ Error as expected: {e}")
    print("  → Shape (2,3) + (2,) fails: rightmost dims 3 ≠ 2 and neither is 1.")

print("\n✅ All AI examples verified and correct.")
print("⚠️  Added column-vector case and failure case not covered by AI.")
