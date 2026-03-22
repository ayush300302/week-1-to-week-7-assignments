# ============================================================
# Assignment — Week 04 · Day 21 (AM Session)
# PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
# Part A — Concept Application (40%)
# Topic: NumPy — Array Operations, Broadcasting, Vectorisation
# ============================================================

import numpy as np

# ─────────────────────────────────────────
# Q1: Create 1D, 2D, 3D arrays
# Indexing, slicing, extract rows/cols
# ─────────────────────────────────────────

print("=" * 60)
print("Q1: Array Creation — 1D, 2D, 3D + Indexing & Slicing")
print("=" * 60)

# 1D Array
arr_1d = np.array([10, 20, 30, 40, 50, 60, 70, 80])
print(f"\n1D Array        : {arr_1d}")
print(f"Index [2]       : {arr_1d[2]}")
print(f"Slice [1:5]     : {arr_1d[1:5]}")
print(f"Last 3 elements : {arr_1d[-3:]}")

# 2D Array
arr_2d = np.array([
    [1,  2,  3,  4],
    [5,  6,  7,  8],
    [9, 10, 11, 12]
])
print(f"\n2D Array:\n{arr_2d}")
print(f"\nRow 0           : {arr_2d[0]}")
print(f"Column 2        : {arr_2d[:, 2]}")
print(f"Element [1][3]  : {arr_2d[1][3]}")
print(f"Subarray [0:2, 1:3]:\n{arr_2d[0:2, 1:3]}")

# 3D Array
arr_3d = np.array([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]],
    [[9, 10], [11, 12]]
])
print(f"\n3D Array (shape {arr_3d.shape}):\n{arr_3d}")
print(f"\nBlock [0]       :\n{arr_3d[0]}")
print(f"Element [2][1][0]: {arr_3d[2][1][0]}")
print(f"Slice [:, 0, :]  :\n{arr_3d[:, 0, :]}")


# ─────────────────────────────────────────
# Q2: Basic operations without loops
# Element-wise ops, mean, variance, std
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q2: Basic NumPy Operations (No Loops)")
print("=" * 60)

a = np.array([10, 20, 30, 40, 50])
b = np.array([5,  4,  3,  2,  1])

print(f"\na              : {a}")
print(f"b              : {b}")
print(f"a + b          : {a + b}")
print(f"a - b          : {a - b}")
print(f"a * b          : {a * b}")
print(f"a / b          : {a / b}")

data = np.array([4, 8, 15, 16, 23, 42, 7, 11, 19, 34])
print(f"\nDataset        : {data}")
print(f"Mean           : {np.mean(data):.4f}")
print(f"Variance       : {np.var(data):.4f}")
print(f"Std Deviation  : {np.std(data):.4f}")


# ─────────────────────────────────────────
# Q3: Broadcasting
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q3: Broadcasting")
print("=" * 60)

matrix = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
])
row_vec = np.array([10, 20, 30])
scalar  = 5

# Add 1D to 2D
result_add = matrix + row_vec
print(f"\nMatrix:\n{matrix}")
print(f"\nRow Vector     : {row_vec}")
print(f"Matrix + Row Vector (broadcasting):\n{result_add}")
print("→ Row vector [10,20,30] is added to EACH row of the matrix.")

# Multiply by scalar
result_scalar = matrix * scalar
print(f"\nMatrix * scalar ({scalar}):\n{result_scalar}")
print("→ Scalar is broadcast to every element of the matrix.")

# Multiply by vector
col_vec = np.array([[2], [3], [4]])   # shape (3,1)
result_vec = matrix * col_vec
print(f"\nColumn Vector:\n{col_vec}")
print(f"Matrix * Column Vector (broadcasting):\n{result_vec}")
print("→ Column vector is broadcast across each column of the matrix.")

print("""
Broadcasting Rules:
  1. Arrays are compared dimension by dimension from the right.
  2. Dimensions are compatible if they are equal OR one of them is 1.
  3. The smaller array is "stretched" to match the larger shape.
  4. No actual data is copied — it's a memory-efficient virtual expansion.
""")


# ─────────────────────────────────────────
# Q4: Vectorised operations
# Square, cube, clip negatives, normalize
# ─────────────────────────────────────────

print("=" * 60)
print("Q4: Vectorised Operations")
print("=" * 60)

arr = np.array([3, -2, 7, -5, 0, 4, -1, 9, 2, -8])
print(f"\nOriginal Array : {arr}")

squares = arr ** 2
cubes   = arr ** 3
print(f"Squares        : {squares}")
print(f"Cubes          : {cubes}")

# Replace negatives with 0
clipped = np.where(arr < 0, 0, arr)
print(f"Negatives → 0  : {clipped}")

# Normalize between 0 and 1
arr_pos = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
normalized = (arr_pos - arr_pos.min()) / (arr_pos.max() - arr_pos.min())
print(f"\nOriginal       : {arr_pos}")
print(f"Normalized     : {normalized}")


# ─────────────────────────────────────────
# Q5: Dataset operations
# Top 5 max, row/col sums, threshold index
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("Q5: Dataset Operations")
print("=" * 60)

np.random.seed(42)
dataset = np.random.randint(1, 100, size=(5, 6))
print(f"\nDataset (5x6):\n{dataset}")

# Top 5 maximum values
flat_sorted = np.sort(dataset.flatten())[::-1]
top5 = flat_sorted[:5]
print(f"\nTop 5 Max Values    : {top5}")

# Row-wise and column-wise sums
row_sums = np.sum(dataset, axis=1)
col_sums = np.sum(dataset, axis=0)
print(f"Row-wise Sums       : {row_sums}")
print(f"Column-wise Sums    : {col_sums}")

# Indices of values greater than threshold
threshold = 70
indices = np.argwhere(dataset > threshold)
print(f"\nValues > {threshold}:")
for idx in indices:
    print(f"  Index {tuple(idx)} → Value: {dataset[idx[0], idx[1]]}")
print()
