import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error, precision_recall_curve, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")
DATA_DIR = Path("data")
ECOMMERCE_FILE = DATA_DIR / "ecommerce_sales_ts.csv"
SENSOR_FILE = DATA_DIR / "sensor_data.csv"
HOLDOUT_DAYS = 30
SEED = 42

def safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}. Place LMS files in ./data")
    return pd.read_csv(path)

def run_adf_test(series: pd.Series) -> dict:
    stat, pvalue, *_ = adfuller(series.dropna())
    return {"adf_stat": stat, "pvalue": pvalue, "is_stationary": pvalue < 0.05}

def load_and_clean_ecommerce() -> pd.DataFrame:
    df = safe_read_csv(ECOMMERCE_FILE)
    date_col = next((c for c in df.columns if "date" in c.lower()), df.columns[0])
    target_col = next((c for c in df.columns if "sale" in c.lower() or "amount" in c.lower()), df.columns[-1])
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    daily = df.groupby(date_col, as_index=False)[target_col].sum().rename(columns={target_col: "sales"})
    daily["sales"] = daily["sales"].interpolate(method="linear").ffill().bfill()
    return daily

def evaluate_arima_baseline(daily: pd.DataFrame) -> dict:
    train = daily.iloc[:-HOLDOUT_DAYS]
    test = daily.iloc[-HOLDOUT_DAYS:]
    model = ARIMA(train["sales"], order=(1, 1, 1)).fit()
    preds = model.forecast(steps=len(test))
    mape = mean_absolute_percentage_error(test["sales"], preds)
    return {"mape": float(mape), "train_rows": len(train), "test_rows": len(test)}

def clean_sensor_data() -> pd.DataFrame:
    df = safe_read_csv(SENSOR_FILE)
    for c in df.columns:
        if c.lower() != "timestamp":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.sort_values("timestamp")
    df = df.drop_duplicates().interpolate().ffill().bfill()
    return df

def sensor_failure_model(clean_df: pd.DataFrame) -> dict:
    label = next((c for c in clean_df.columns if "fail" in c.lower() or "target" in c.lower()), clean_df.columns[-1])
    X = clean_df.drop(columns=[label]).select_dtypes(include=[np.number])
    y = clean_df[label].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, random_state=SEED, class_weight="balanced")
    clf.fit(X_train, y_train)
    p = clf.predict_proba(X_test)[:, 1]
    precision, recall, th = precision_recall_curve(y_test, p)
    f1_vals = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
    best_idx = int(np.nanargmax(f1_vals))
    y_hat = (p >= th[best_idx]).astype(int)
    return {"best_threshold": float(th[best_idx]), "f1": float(f1_score(y_test, y_hat)), "positive_alert_rate": float(y_hat.mean())}

def main() -> None:
    daily = load_and_clean_ecommerce()
    print("Sub-step 1 (ADF):", run_adf_test(daily["sales"]))
    print("Sub-step 3 baseline:", evaluate_arima_baseline(daily))
    sensor_df = clean_sensor_data()
    print("Sub-step 5 model:", sensor_failure_model(sensor_df))

if __name__ == "__main__":
    main()
