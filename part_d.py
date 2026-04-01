# Part D — AI-Augmented Task
# Prompt AI and document + evaluate the output

# ─────────────────────────────────────────────────────────────────────────────
# PROMPT USED
# ─────────────────────────────────────────────────────────────────────────────

PROMPT = """
Explain Logistic Regression with Python example using sklearn on SUV dataset.
"""

# ─────────────────────────────────────────────────────────────────────────────
# AI OUTPUT (documented below)
# ─────────────────────────────────────────────────────────────────────────────

"""
AI RESPONSE (summarised):

Logistic Regression is a classification algorithm that predicts the probability
of a binary outcome using the sigmoid function. Below is the example code
provided by the AI:

--- AI-Generated Code ---

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
df = pd.read_csv("suv_data.csv")

# Encode Gender
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

# Features and target
X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Train
classifier = LogisticRegression(random_state=0)
classifier.fit(X_train, y_train)

# Evaluate
y_pred = classifier.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

--- End of AI-Generated Code ---
"""

# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION OF AI OUTPUT
# ─────────────────────────────────────────────────────────────────────────────

"""
EVALUATION:

1. Is the code correct?
   YES — The AI-generated code is functionally correct.
   - Data loading, encoding, splitting, scaling, training, and evaluation
     are all present and implemented properly.
   - Uses fit_transform on train and transform on test (correct approach).

2. Are the steps complete?
   MOSTLY YES — The following steps are covered:
     ✅ Data loading
     ✅ Encoding categorical variable (Gender)
     ✅ Feature selection
     ✅ Train-test split
     ✅ Feature scaling
     ✅ Model training
     ✅ Accuracy and Confusion Matrix evaluation

   Minor gaps observed:
     ⚠ Missing values check — AI assumed no missing data without verifying.
     ⚠ No dropna() or isnull() check before encoding.
     ⚠ Used manual map() instead of LabelEncoder (works, but less scalable).
     ⚠ No visualization (decision boundary or confusion matrix plot).

3. Corrections applied in Parts A and B:
   - Added df.dropna() and df.isnull().sum() for robustness.
   - Used LabelEncoder for flexibility with unseen labels.
   - Added confusion matrix visualization.
   - Added comparison across different test sizes.

CONCLUSION:
The AI output provides a solid starting pipeline. With minor additions
for robustness and visualization, it forms a complete ML workflow.
"""

print("Part D — AI Prompt, Output, and Evaluation are documented above.")
print("Please refer to the docstrings in this file for full details.")


# ─────────────────────────────────────────────────────────────────────────────
# RUNNING THE VERIFIED AI CODE (with fixes applied)
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("suv_data.csv")
df.dropna(inplace=True)                          # fix: added null handling

le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])    # fix: using LabelEncoder

X = df[["Age", "EstimatedSalary"]]
y = df["Purchased"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

sc = StandardScaler()
X_train_sc = sc.fit_transform(X_train)
X_test_sc  = sc.transform(X_test)

classifier = LogisticRegression(random_state=0)
classifier.fit(X_train_sc, y_train)

y_pred = classifier.predict(X_test_sc)
print("\n── Verified AI Code Output ──")
print(f"Accuracy       : {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
