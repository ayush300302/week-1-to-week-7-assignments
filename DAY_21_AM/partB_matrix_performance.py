# ============================================================
# Assignment — Week 04 · Day 21 (AM Session)
# PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
# Part B — Stretch Problem (30%)
# ============================================================

import numpy as np
import time

# ─────────────────────────────────────────
# B1: Matrix Operations
# Multiplication, Transpose, Determinant
# ─────────────────────────────────────────

print("=" * 60)
print("B1: Matrix Operations")
print("=" * 60)

A = np.array([
    [2, 3, 1],
    [4, 1, 5],
    [0, 2, 3]
])

B = np.array([
    [1, 0, 2],
    [3, 1, 0],
    [2, 4, 1]
])

print(f"\nMatrix A:\n{A}")
print(f"\nMatrix B:\n{B}")

# Matrix Multiplication
mat_mul = np.dot(A, B)
print(f"\nA × B (Matrix Multiplication):\n{mat_mul}")

# Transpose
A_T = A.T
print(f"\nTranspose of A:\n{A_T}")

# Determinant
det_A = np.linalg.det(A)
print(f"\nDeterminant of A : {det_A:.4f}")
print(f"  (Non-zero det → A is invertible / linearly independent rows)")


# ─────────────────────────────────────────
# B2: Solve System of Linear Equations
# 2x + y = 8
# x + 3y = 11
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("B2: Solving System of Linear Equations")
print("=" * 60)

print("""
System of equations:
  2x +  y = 8
   x + 3y = 11
""")

# Coefficient matrix and constants
coeff = np.array([
    [2, 1],
    [1, 3]
])
constants = np.array([8, 11])

solution = np.linalg.solve(coeff, constants)
x, y = solution

print(f"Coefficient Matrix:\n{coeff}")
print(f"Constants         : {constants}")
print(f"\nSolution → x = {x:.4f}, y = {y:.4f}")

# Verify solution
lhs = coeff @ solution
print(f"\nVerification — A·x = {lhs}  (expected: {constants})")
print("✅ Solution verified!" if np.allclose(lhs, constants) else "❌ Mismatch!")

# Extended 3-variable system
print("""
\n3-variable system:
  3x +  y -  z = 2
   x - 2y + 3z = 9
  2x +  y + 2z = 11
""")

coeff3 = np.array([
    [ 3,  1, -1],
    [ 1, -2,  3],
    [ 2,  1,  2]
])
const3 = np.array([2, 9, 11])
sol3 = np.linalg.solve(coeff3, const3)
print(f"Solution → x={sol3[0]:.4f}, y={sol3[1]:.4f}, z={sol3[2]:.4f}")
print("✅ Verified!" if np.allclose(coeff3 @ sol3, const3) else "❌ Mismatch!")


# ─────────────────────────────────────────
# B3: Performance Comparison
# Python loop vs NumPy for large array sum
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("B3: Performance — Python Loop vs NumPy")
print("=" * 60)

SIZE = 5_000_000
large_array = np.random.rand(SIZE)
large_list  = large_array.tolist()

# Python loop
start = time.time()
total = 0
for val in large_list:
    total += val
loop_time = time.time() - start
print(f"\nArray size         : {SIZE:,}")
print(f"Python Loop Sum    : {total:.4f}")
print(f"Python Loop Time   : {loop_time:.6f} seconds")

# NumPy
start = time.time()
np_total = np.sum(large_array)
numpy_time = time.time() - start
print(f"\nNumPy Sum          : {np_total:.4f}")
print(f"NumPy Time         : {numpy_time:.6f} seconds")

speedup = loop_time / numpy_time
print(f"\nSpeedup            : NumPy is ~{speedup:.1f}x faster")

print("""
Why is NumPy faster?
  1. Vectorisation  → NumPy operations run in compiled C code internally,
                      not interpreted Python bytecode.
  2. Contiguous Memory → NumPy stores arrays in contiguous blocks of memory
                         (unlike Python lists of objects), enabling CPU cache
                         optimisation and SIMD instructions.
  3. No Loop Overhead → Python loops have significant per-iteration overhead
                        (type checking, garbage collection, object lookups).
  4. BLAS/LAPACK      → NumPy uses optimised math libraries under the hood
                        for operations like dot products and matrix math.
""")
