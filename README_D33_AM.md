# D33 AM – SVM & KNN: Handwritten Digit Classifier

**Week 6 | Machine Learning & AI | IIT Gandhinagar – PG Diploma in AI-ML**

---

## Overview
Handwritten digit classification using SVM and KNN on the sklearn `load_digits` dataset. Covers GridSearchCV tuning, FAISS approximate nearest neighbour search, and from-scratch KNN implementation.

---

## Notebook
`SVM_KNN_Solution.ipynb`

---

## Parts Covered

### Part A – Digit Classifier (40%)
- Loaded `sklearn.datasets.load_digits` (1797 samples, 64 features)
- Applied `StandardScaler` (fit on train only)
- SVM RBF tuned via `GridSearchCV` → best: `C=10, gamma=0.001`
- KNN optimal K found via cross-validation → `K=3`
- Confusion matrices and per-class F1 scores compared
- Most confused digit pairs: **(3↔8), (4↔9), (1↔7)**

**Results:**
| Model | Accuracy |
|---|---|
| SVM (RBF, C=10, gamma=0.001) | ~0.98 |
| KNN (K=3) | ~0.97 |

---

### Part B – FAISS Approximate KNN (30%)
- Implemented `IndexFlatL2` (exact) and `IndexIVFFlat` (approximate) FAISS indexes
- Speed comparison over 1000 queries: sklearn KNN vs FAISS Flat vs FAISS IVF
- FAISS IVF is ~10–20x faster with negligible accuracy loss

---

### Part C – Interview Ready (20%)
- **Q1:** SVM vs Logistic Regression — objective, loss, support vectors vs all-points
- **Q2:** `knn_from_scratch()` using NumPy Euclidean distance + majority vote
- **Q3:** Debug — missing `StandardScaler` causes salary to dominate RBF distance → 0.50 accuracy

---

### Part D – AI-Augmented Task (10%)
- Decision boundary visualization as C varies from 0.01 → 100
- Kernel trick explained via **Crumpled Paper analogy**

---

## How to Run
```bash
pip install scikit-learn numpy matplotlib seaborn faiss-cpu
jupyter notebook SVM_KNN_Solution.ipynb
# Kernel → Restart & Run All
```

---

## Key Concepts
- Maximum margin classifier, hard/soft margin, C parameter
- RBF kernel, gamma parameter, support vectors
- KNN distance metrics, curse of dimensionality, scaling importance
- Approximate nearest neighbours (FAISS) for large-scale similarity search
