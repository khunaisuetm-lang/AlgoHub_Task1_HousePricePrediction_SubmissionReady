"""
train.py
--------
Train regression models for the House Price Prediction project,
evaluate them, and save the best model plus metadata in the
project root so the Streamlit app can load them reliably.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocess import full_pipeline

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "house_data.csv"
MODEL_PATH = ROOT_DIR / "model.pkl"
ZIP_MAP_PATH = ROOT_DIR / "zip_freq_map.pkl"
METRICS_PATH = ROOT_DIR / "metrics.json"


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print(f"\n{name}")
    print(f"  MAE  : {mae:,.2f}")
    print(f"  RMSE : {rmse:,.2f}")
    print(f"  R2   : {r2:.4f}")

    return {"model": name, "mae": mae, "rmse": rmse, "r2": r2}


def main():
    X, y, df = full_pipeline(str(DATA_PATH))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = []

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    results.append(evaluate("Linear Regression", lr, X_test, y_test))

    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    results.append(evaluate("Random Forest Regressor", rf, X_test, y_test))

    best = max(results, key=lambda r: r["r2"])
    print(f"\nBest model: {best['model']} (R2 = {best['r2']:.4f})")

    best_model = rf if best["model"] == "Random Forest Regressor" else lr

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(df["zip_code"].value_counts().to_dict(), ZIP_MAP_PATH)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved artifacts to: {ROOT_DIR}")


if __name__ == "__main__":
    main()
