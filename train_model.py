# train_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

# === CONFIG ===
CSV_PATH = "blast_data_M.csv"   # change if your file name is different
MODEL_PATH = "ppv_model.pkl"

FEATURE_COLS = [
    "Burden (m)",
    "Stemming(m)",
    "Spacing(m)",
    "Hole (Nos)",
    "Explosive(kg)",
    "Total Drill (RMT)",
    "Seis. Dist. (m)",
]

TARGET_COL = "PPV MON"

def load_and_clean_data(csv_path: str):
    print(f"Loading data from {csv_path} ...")
    df = pd.read_csv(csv_path)

    # Keep only the columns we actually need
    missing_cols = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"These required columns are missing in CSV: {missing_cols}")

    df = df[FEATURE_COLS + [TARGET_COL]]

    # Replace text NA / NIL etc. with real NaN
    df = df.replace(
        ["NA", "NIL", "nil", "NaN", "", " "],
        np.nan
    )

    # Convert features & target to numeric (non-numeric goes to NaN)
    for col in FEATURE_COLS + [TARGET_COL]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with missing in features or target
    before = len(df)
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])
    after = len(df)
    print(f"Dropped {before - after} bad/malformed rows. Remaining: {after}")

    return df

def train_model(df: pd.DataFrame):
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training RandomForestRegressor ...")
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"R² score : {r2:.4f}")
    print(f"MAE      : {mae:.4f}")

    return model

def save_model(model, path: str):
    joblib.dump(model, path)
    print(f"Model saved to {path}")

def main():
    df = load_and_clean_data(CSV_PATH)
    model = train_model(df)
    save_model(model, MODEL_PATH)

if __name__ == "__main__":
    main()
