import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, precision_recall_curve, confusion_matrix
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")
DATA_DIR = Path("data")
DATA_FILE = DATA_DIR / "hospital_records.csv"
SEED = 42
HIDDEN_1 = 16
HIDDEN_2 = 8
LEARNING_RATE = 0.01
EPOCHS = 300

def safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}. Place hospital_records.csv in ./data")
    return pd.read_csv(path)

def audit_data_quality(df: pd.DataFrame) -> dict:
    issues = {"missing_values": df.isna().sum()[df.isna().sum() > 0].to_dict(), "duplicates": int(df.duplicated().sum())}
    if "age" in df.columns:
        age = pd.to_numeric(df["age"], errors="coerce")
        issues["invalid_age"] = int(((age < 0) | (age > 120)).sum())
    if "bmi" in df.columns:
        bmi = pd.to_numeric(df["bmi"], errors="coerce")
        issues["invalid_bmi"] = int(((bmi < 10) | (bmi > 80)).sum())
    return issues

def clean_hospital_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().drop_duplicates()
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].astype(str).str.strip()
    if "age" in out.columns:
        out["age"] = pd.to_numeric(out["age"], errors="coerce").clip(0, 120)
    if "bmi" in out.columns:
        out["bmi"] = pd.to_numeric(out["bmi"], errors="coerce")
        out.loc[(out["bmi"] < 10) | (out["bmi"] > 80), "bmi"] = np.nan
    for c in out.columns:
        if out[c].dtype != object:
            out[c] = out[c].fillna(out[c].median())
        else:
            mode = out[c].mode()
            out[c] = out[c].fillna(mode.iloc[0] if not mode.empty else "Unknown")
    return out

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))

def train_numpy_nn(X_train, y_train):
    n, d = X_train.shape
    rng = np.random.default_rng(SEED)
    W1 = rng.normal(0, 0.1, size=(d, HIDDEN_1)); b1 = np.zeros((1, HIDDEN_1))
    W2 = rng.normal(0, 0.1, size=(HIDDEN_1, HIDDEN_2)); b2 = np.zeros((1, HIDDEN_2))
    W3 = rng.normal(0, 0.1, size=(HIDDEN_2, 1)); b3 = np.zeros((1, 1))
    y = y_train.reshape(-1, 1)
    losses = []
    for _ in range(EPOCHS):
        z1 = X_train @ W1 + b1; a1 = np.maximum(0, z1)
        z2 = a1 @ W2 + b2; a2 = np.maximum(0, z2)
        z3 = a2 @ W3 + b3; p = sigmoid(z3)
        losses.append(float(-np.mean(y*np.log(p+1e-9) + (1-y)*np.log(1-p+1e-9))))
        dz3 = (p - y) / n
        dW3 = a2.T @ dz3; db3 = dz3.sum(axis=0, keepdims=True)
        da2 = dz3 @ W3.T; dz2 = da2 * (z2 > 0)
        dW2 = a1.T @ dz2; db2 = dz2.sum(axis=0, keepdims=True)
        da1 = dz2 @ W2.T; dz1 = da1 * (z1 > 0)
        dW1 = X_train.T @ dz1; db1 = dz1.sum(axis=0, keepdims=True)
        W3 -= LEARNING_RATE * dW3; b3 -= LEARNING_RATE * db3
        W2 -= LEARNING_RATE * dW2; b2 -= LEARNING_RATE * db2
        W1 -= LEARNING_RATE * dW1; b1 -= LEARNING_RATE * db1
    return (W1,b1,W2,b2,W3,b3), losses

def predict_numpy_nn(X, params):
    W1,b1,W2,b2,W3,b3 = params
    a1 = np.maximum(0, X @ W1 + b1)
    a2 = np.maximum(0, a1 @ W2 + b2)
    return sigmoid(a2 @ W3 + b3).ravel()

def main():
    df = safe_read_csv(DATA_FILE)
    print("Sub-step 1 audit:", audit_data_quality(df))
    clean = clean_hospital_data(df)
    label_col = next((c for c in clean.columns if "readmit" in c.lower()), clean.columns[-1])
    y = pd.to_numeric(clean[label_col], errors="coerce").fillna(0).astype(int).values
    X = pd.get_dummies(clean.drop(columns=[label_col]), drop_first=True)
    X_train, X_test, y_train, y_test = train_test_split(X.values, y, test_size=0.2, random_state=SEED, stratify=y)
    scaler = StandardScaler(); X_train = scaler.fit_transform(X_train); X_test = scaler.transform(X_test)
    params, losses = train_numpy_nn(X_train, y_train)
    probs = predict_numpy_nn(X_test, params)
    precision, recall, thresholds = precision_recall_curve(y_test, probs)
    score = recall[:-1] * 5 + precision[:-1]
    idx = int(np.argmax(score)); t = float(thresholds[idx]); pred = (probs >= t).astype(int)
    print("Sub-step 4 F1:", float(f1_score(y_test, pred)))
    print("Sub-step 5 threshold:", t)
    print("Confusion matrix:
", confusion_matrix(y_test, pred))
    baseline = MLPClassifier(hidden_layer_sizes=(HIDDEN_1, HIDDEN_2), random_state=SEED, max_iter=400)
    baseline.fit(X_train, y_train)
    print("Sklearn baseline F1:", float(f1_score(y_test, baseline.predict(X_test))))
    plt.plot(losses); plt.title("Training Loss Curve"); plt.xlabel("Epoch"); plt.ylabel("Binary Cross-Entropy"); plt.tight_layout(); plt.savefig("training_loss_curve.png", dpi=150)

if __name__ == "__main__":
    main()
