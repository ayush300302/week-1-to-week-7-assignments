# 📘 Week 04 · Day 22 — Assignment Submission
**PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar**

---

## 🔗 GitHub Repository Links

| Session | Repository Link |
|---------|----------------|
| **AM Session** — Pandas & Matplotlib | https://github.com/ayush300302/DAY_22_AM |
| **PM Session** — ML Types, Regression & Classification | https://github.com/ayush300302/DAY_22_PM |

---

## 🌅 AM Session — Pandas & Matplotlib

**Topics:** loc, iloc, Filtering, describe(), Histogram, Bar Plot, Line Chart, KDE Plot

---

### Part A — Concept Application

**Task 1 — loc & iloc (3 examples each):**
For `loc`, I used label-based selection to extract rows by range, filter CS department students, and slice a column range by name. For `iloc`, I used integer positions to get the first 5 rows and first 4 columns, the last 5 rows and last 3 columns, and every 50th row with specific column positions.

**Task 2 — Filtering:**
I applied three multi-condition filters using `&` and `.isin()`: high achievers with CGPA ≥ 8.5 AND attendance ≥ 85%, CS/Electrical students who passed, and at-risk students with low attendance AND failed status.

**Task 3 — Descriptive Statistics:**
I called `describe()` on numerical columns and manually interpreted each metric. Key insights: Math std ≈ 17 indicates wide performance variation; CGPA mean ≈ 7.5 close to median indicates symmetric distribution; minimum attendance of 55% flags at-risk students.

**Task 4 — Histogram:**
Plotted CGPA distribution with mean line. Observed a roughly uniform spread from 5.0 to 10.0 with no extreme skewness — consistent with the synthetic generation method.

**Task 5 — Bar Plot:**
Grouped average CGPA by department and plotted a bar chart with value labels on each bar. All departments showed similar CGPA (~7.4–7.6), as expected from random data.

**Task 6 — Line Chart:**
Binned students into 20 ID groups and plotted rolling average CGPA trend. No clear upward/downward trend — consistent with random data. Explained how real data would show cohort trends.

**Task 7 — KDE Plot:**
Implemented KDE manually using Gaussian kernel and Silverman's bandwidth rule (no seaborn). Plotted KDE alongside histogram for attendance. Explained that KDE gives a smoother, continuous view of distribution compared to the bin-dependent histogram.

---

### Part B — Stretch Problem

**B1 — Grouped Analysis:**
Used `groupby("Department")` to compute mean values for Attendance, Math, Science, English, and CGPA per department. Also grouped by Gender to compare CGPA and Attendance.

**B2 — Grouped Bar Plots:**
Visualised department-wise CGPA and Attendance in a side-by-side subplot. Added value labels on each bar for clarity.

**B3 — Math vs Science Comparison:**
Plotted KDE curves for both subjects on the same axes — both show similar distributions with nearly identical means. Added a rolling average line chart to compare score trends across student indices.

---

### Part C — Interview Ready

**Q1 — loc vs iloc:** Explained label-based vs integer-based indexing, inclusive vs exclusive end behaviour, and when to use each. Included a comparison table.

**Q2 — Filter above average:** Implemented `filter_above_average(df, column)` that computes mean and returns rows exceeding it. Applied to CGPA, Attendance, and Math columns.

**Q3 — describe():** Explained all 8 statistics (count, mean, std, min, Q1, median, Q3, max), how to detect missing data, skewness, and outliers using IQR from the output.

---

### Part D — AI-Augmented Task

**Prompt:** *"Explain how to perform data analysis using Pandas and visualization using Matplotlib with examples."*

AI provided correct examples for filtering, groupby, histogram, and bar plot. I verified all outputs. Noted that the AI used seaborn for KDE (replaced with manual implementation), used `plt.show()` instead of `plt.savefig()`, and provided no interpretation of the plots — only drawing instructions.

---

## 🌆 PM Session — ML Types, Regression & Classification

**Topics:** Types of Machine Learning, Regression, Classification, Pandas

---

### Part A — Concept Application

**Task 1 — ML Problem Identification:**
Identified two tasks in the dataset — Price_lakhs as a regression target (continuous real-valued output) and Loan_Approved as a classification target (binary label). Both are supervised learning since labelled data is available.

**Task 2 — Data Handling:**
Introduced 30 missing values into Age_years and Distance_km columns. Handled using `fillna(median)` — safer than `dropna()` as it preserves all 600 rows. Selected relevant features separately for regression and classification tasks.

**Task 3 — Manual Regression:**
Implemented linear regression using `np.linalg.lstsq()` with a bias column. Evaluated using MSE, RMSE, and R². Plotted actual vs predicted scatter — points close to the diagonal confirm good fit.

**Task 4 — Manual Classification:**
Applied a median price threshold to classify loan approval. Computed accuracy manually and added a confusion matrix with TP, TN, FP, FN. Also computed precision and recall.

**Task 5 — Comparison Table:**
Compared regression and classification across output type, use cases, loss functions, evaluation metrics, and example outputs in a formatted table.

---

### Part B — Stretch Problem

**B1 — Correlation Analysis:**
Computed the full correlation matrix using Pandas `.corr()` and plotted a heatmap using `imshow`. Identified Area_sqft and Bedrooms as most positively correlated with price; Age_years and Distance_km as negatively correlated. Random_Noise showed near-zero correlation, confirming it is irrelevant.

**B2 — Model Improvement via Feature Selection:**
Compared three models: all 9 features, selected high-correlation features, and top-3 features only. The selected feature model achieved better or equal MSE while using fewer inputs — confirming that removing irrelevant features improves generalisation.

**B3 — Feature Selection Impact:**
Explained that irrelevant features add noise to learned weights in regression and blur decision boundaries in classification. Described methods to identify important features: correlation, tree-based importance, Lasso regularisation, and mutual information.

---

### Part C — Interview Ready

**Q1 — Types of ML:** Explained all three types with sub-categories, real-world examples, and key algorithms. Supervised (regression/classification), Unsupervised (clustering/dimensionality reduction), Reinforcement (agent-environment reward loop).

**Q2 — Filter & Compute Average:** Filtered approved loans and computed average Area_sqft, Bedrooms, Price, and Age. Also filtered high-value houses and computed loan approval rate for that subset. Used `groupby` to compare furnished vs unfurnished prices.

**Q3 — Regression vs Classification:** Explained with real-world examples, comparison table, and practical rule: continuous target → regression, discrete label → classification.

---

### Part D — AI-Augmented Task

**Prompt:** *"Explain types of machine learning, regression, and classification with Python examples using Pandas."*

The AI gave correct explanations for all three ML types and provided working sklearn-based code for regression and classification. I verified the logic. Noted limitations: AI used sklearn entirely (no manual implementation), used `dropna()` instead of safer `fillna(median)`, did not split into train/test sets (overestimates performance), and provided no code for reinforcement learning. Reimplemented regression and classification manually.

---

## 📁 Repository Structure

```
├── AM/
│   ├── partA_pandas_matplotlib.py     # loc, iloc, filtering, describe, all 4 plots
│   ├── partB_grouped_analysis.py      # groupby, bar plots, KDE & line comparison
│   ├── partC_interview_ready.py       # loc vs iloc, filter function, describe Q&A
│   └── partD_ai_augmented.py         # AI verified, KDE reimplemented, plots saved
│
├── PM/
│   ├── partA_ml_regression_classification.py  # ML types, missing values, regression, classification
│   ├── partB_feature_analysis.py              # Correlation, feature selection, model comparison
│   ├── partC_interview_ready.py               # ML types Q&A, filter/avg code, reg vs cls
│   └── partD_ai_augmented.py                 # AI verified, manual reimplementation
│
└── README.md
```

---

*Submitted by: Ayush Patil | IIT Gandhinagar*
