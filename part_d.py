# Part D — AI-Augmented Task (PM Session)
# Prompt Documentation, Output Evaluation, and Verified Run

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: PROMPT USED
# ─────────────────────────────────────────────────────────────────────────────

PROMPT = """
Explain Logistic Regression with Python example using sklearn on SUV dataset.
"""

print("=" * 60)
print("         PART D — AI-AUGMENTED TASK DOCUMENTATION")
print("=" * 60)

print(f"""
── Prompt Used ──
{PROMPT.strip()}
""")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: AI OUTPUT (Documented)
# ─────────────────────────────────────────────────────────────────────────────

AI_OUTPUT_DOCUMENTATION = """
── AI Response Summary ──

The AI provided the following explanation and code:

EXPLANATION:
  Logistic Regression applies the sigmoid function to predict binary outcomes.
  It is commonly used for binary classification tasks like purchase prediction.

CODE PROVIDED BY AI:
──────────────────────────────────────────────
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("suv_data.csv")
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

classifier = LogisticRegression(random_state=0)
classifier.fit(X_train, y_train)

y_pred = classifier.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:", confusion_matrix(y_test, y_pred))
──────────────────────────────────────────────
"""

print(AI_OUTPUT_DOCUMENTATION)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: STRUCTURED EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

EVALUATION = """
── Evaluation of AI Output ──

CRITERION 1: Is the code correct?
  ✅ YES — The pipeline is functionally correct.
     - fit_transform on train, transform on test: CORRECT (no data leakage).
     - LogisticRegression with random_state: reproducible results.
     - accuracy_score and confusion_matrix: correctly imported and used.

CRITERION 2: Are the steps complete?
  ✅ Covered:
     • Data loading
     • Gender encoding (manual map)
     • Feature selection (Age, EstimatedSalary)
     • Train-test split (80/20)
     • Standard scaling
     • Logistic Regression training
     • Accuracy and confusion matrix output

  ⚠  Missing / Improvable:
     • No missing value check (df.isnull().sum() / dropna)
       → Risk: Silent errors if dataset has NaN rows
     • Used hardcoded map() instead of LabelEncoder
       → Risk: Fails silently if new gender values appear
     • No visualization (confusion matrix heatmap, decision boundary)
       → Reduces interpretability of results
     • No classification report (precision, recall, F1)
       → Accuracy alone can be misleading on imbalanced datasets
     • No split-size comparison
       → Missing Part B's improvement task

VERDICT:
  The AI output is a good baseline (80% complete) but lacks robustness
  checks and visualization. All gaps were addressed in Parts A, B, and C.
"""

print(EVALUATION)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: RUNNING CORRECTED CODE
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("── Running Corrected & Verified Code ──")

df = pd.read_csv("suv_data.csv")

# Robustness: check and handle missing values
missing_before = df.isnull().sum().sum()
df.dropna(inplace=True)
print(f"  Missing values removed: {missing_before}")

# Better encoding
le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])

X = df[["Age", "EstimatedSalary"]]
y = df["Purchased"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

sc = StandardScaler()
X_train_sc = sc.fit_transform(X_train)
X_test_sc  = sc.transform(X_test)

classifier = LogisticRegression(random_state=0, max_iter=200)
classifier.fit(X_train_sc, y_train)

y_pred = classifier.predict(X_test_sc)

print(f"\n  Accuracy       : {accuracy_score(y_test, y_pred)*100:.2f}%")
print(f"\n  Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
print(f"\n  Classification Report:\n{classification_report(y_test, y_pred, target_names=['Not Purchased', 'Purchased'])}")
print("  ✓ All gaps from AI output have been addressed.")
