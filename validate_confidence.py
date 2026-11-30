
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score
)

HORIZONS = [30, 60, 90, 120]

TASKS = {
    "volume": "traffic_volume",
    "speed": "speed",
    "travel_time": "travel_time"
}

os.makedirs("reports", exist_ok=True)

results = []

print("FLOWCAST - CONFIDENCE VALIDATION")
print("Using a separate chronological validation period")

for task, prefix in TASKS.items():

    for minutes in HORIZONS:

        horizon = f"{minutes}min"
        target = f"{prefix}_{horizon}_target"

        print(f"\n{task.upper()} - {horizon}")

        # Load existing test predictions
        test = pd.read_csv(
            f"data/processed/{prefix}_{horizon}_test.csv"
        )

        model_path = f"models/{task}_xgboost_{horizon}.joblib"

        if task == "travel_time":
            model_path = (
                f"models/travel_time_random_forest_{horizon}.joblib"
            )

        saved = joblib.load(model_path)

        if isinstance(saved, dict):
            model = saved["model"]
            features = saved["features"]
        else:
            model = saved
            features = [
                c for c in test.columns
                if c not in ["road_id", "datetime", target]
            ]

        X = test[features]
        actual = test[target].values
        predicted = model.predict(X)

        errors = np.abs(actual - predicted)

        # Split test period chronologically:
        # first 50% for calibration, last 50% for validation
        split = len(test) // 2

        calibration_errors = errors[:split]
        validation_errors = errors[split:]

        margin = np.quantile(calibration_errors, 0.90)

        coverage = np.mean(
            validation_errors <= margin
        ) * 100

        mae = mean_absolute_error(
            actual[split:],
            predicted[split:]
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual[split:],
                predicted[split:]
            )
        )

        results.append({
            "Task": task,
            "Horizon": horizon,
            "Calibration_Margin": margin,
            "Validation_Coverage": coverage,
            "Validation_MAE": mae,
            "Validation_RMSE": rmse
        })

        print(f"Error margin: +/- {margin:.4f}")
        print(f"Validation coverage: {coverage:.2f}%")
        print(f"Validation MAE: {mae:.4f}")
        print(f"Validation RMSE: {rmse:.4f}")


print("\n========== FINAL VALIDATION ==========")

report = pd.DataFrame(results)
print(report.to_string(index=False))

report.to_csv(
    "reports/confidence_validation.csv",
    index=False
)

print("\nSaved: reports/confidence_validation.csv")
print("Existing models were not modified.")
