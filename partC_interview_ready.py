# ============================================================
# Assignment — Week 04 · Day 21 (AM Session)
# PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
# Part C — Interview Ready (20%)
# ============================================================

import numpy as np

# ─────────────────────────────────────────
# Q1: NumPy Broadcasting — Written Answer
# ─────────────────────────────────────────

print("=" * 60)
print("Q1: NumPy Broadcasting — What & Why")
print("=" * 60)
print("""
What is Broadcasting?
  Broadcasting is NumPy's mechanism to perform arithmetic operations
  on arrays of DIFFERENT shapes without explicitly copying data.
  NumPy "virtually" expands the smaller array to match the larger one.

How it works (rules):
  1. Compare dimensions from RIGHT to LEFT.
  2. Two dimensions are compatible if:
       - They are equal, OR
       - One of them is 1.
  3. The array with size-1 dimension is stretched to match the other.
  4. If shapes are incompatible → ValueError is raised.

Example:
  Shape (3, 3) + Shape (3,)  → valid   (3 matches 3)
  Shape (3, 3) + Shape (1, 3)→ valid   (1 is broadcast to 3)
  Shape (3, 3) + Shape (2,)  → ERROR   (3 ≠ 2, neither is 1)

Why is it useful?
  1. Eliminates explicit loops → cleaner, more readable code.
  2. Memory efficient → no actual data duplication happens.
  3. Much faster than equivalent Python for-loops.
  4. Enables natural mathematical notation (matrix + vector, etc.).
  
Real-world use:
  - Subtracting the mean from each row for normalization.
  - Adding a bias vector to all rows of a neural network layer.
  - Scaling image pixel channels independently.
""")


# ─────────────────────────────────────────
# Q2 (Coding): normalize(X) function
# ─────────────────────────────────────────

print("=" * 60)
print("Q2: normalize(X) — Scale Values Between 0 and 1")
print("=" * 60)


def normalize(X):
    """
    Normalize array X to range [0, 1] using Min-Max scaling.

    Formula: X_norm = (X - X_min) / (X_max - X_min)

    Args:
        X : NumPy array (1D or 2D)

    Returns:
        Normalized NumPy array with values in [0, 1]
    """
    X_min = np.min(X)
    X_max = np.max(X)
    if X_max == X_min:
        return np.zeros_like(X, dtype=float)
    return (X - X_min) / (X_max - X_min)


# Test on 1D array
arr1d = np.array([5, 10, 15, 20, 25, 50, 100])
print(f"\n1D Array        : {arr1d}")
print(f"Normalized      : {normalize(arr1d)}")

# Test on 2D array
arr2d = np.array([
    [10, 50, 30],
    [80, 20, 60],
    [40, 70, 90]
])
norm2d = normalize(arr2d)
print(f"\n2D Array:\n{arr2d}")
print(f"Normalized:\n{norm2d.round(4)}")
print(f"\nMin after norm  : {norm2d.min():.1f}  (expected: 0.0)")
print(f"Max after norm  : {norm2d.max():.1f}  (expected: 1.0)")


# ─────────────────────────────────────────
# Q3: Vectorisation vs Loops — Written
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q3: Vectorisation vs Loops — Why NumPy is Faster")
print("=" * 60)
print("""
Python Loop:
  - Executes one element at a time in interpreted Python.
  - Each iteration has overhead: type checking, memory lookup,
    reference counting, garbage collection.
  - Slow for large datasets — O(n) interpreted operations.

Vectorisation (NumPy):
  - Applies operations to the ENTIRE array at once.
  - Internally calls pre-compiled C/Fortran routines.
  - CPU processes multiple elements simultaneously using
    SIMD (Single Instruction, Multiple Data) instructions.
  - No Python loop overhead whatsoever.

Key Reasons NumPy is Faster:
  1. C Implementation  → NumPy core is written in C; far faster than
                         Python's interpreted bytecode.
  2. Contiguous Memory → Elements stored in continuous memory blocks;
                         enables cache-friendly access patterns.
  3. SIMD / AVX        → Modern CPUs can add 4–8 floats simultaneously;
                         NumPy exploits this, Python loops cannot.
  4. No Type Overhead  → NumPy arrays are typed (float64, int32 etc.);
                         Python lists store generic objects with overhead.
  5. BLAS / LAPACK     → Optimised libraries used for linear algebra ops.

Example speedup: For an array of 5 million elements, NumPy is typically
50–200x faster than an equivalent Python for-loop.

Rule of thumb: If you find yourself writing a loop over a NumPy array,
there is almost always a vectorised equivalent that is faster and cleaner.
""")
