
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score

HORIZONS = [30, 60, 90, 120]

os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

REPORT = []

print("FLOWCAST - CONFIDENCE CALIBRATION")


def load_model(path):
    obj = joblib.load(path)

    if isinstance(obj, dict):
        return obj["model"], obj.get("features"), obj.get("encoder")

    return obj, None, None


def get_features(data, target, saved_features=None):
    if saved_features:
        return data[saved_features]

    excluded = ["road_id", "datetime", target]
    columns = [c for c in data.columns if c not in excluded]
    return data[columns]


# Regression uncertainty calibration
REGRESSION_TASKS = {
    "volume": "traffic_volume",
    "speed": "speed",
    "travel_time": "travel_time"
}

for task, prefix in REGRESSION_TASKS.items():

    for minutes in HORIZONS:

        horizon = f"{minutes}min"
        print(f"\n{task.upper()} - {horizon}")

        target = f"{prefix}_{horizon}_target"

        test = pd.read_csv(
            f"data/processed/{prefix}_{horizon}_test.csv"
        )

        model_path = f"models/{task}_xgboost_{horizon}.joblib"

        if task == "travel_time":
            model_path = (
                f"models/travel_time_random_forest_{horizon}.joblib"
            )

        model, saved_features, encoder = load_model(model_path)

        X = get_features(test, target, saved_features)
        actual = test[target].values
        predicted = model.predict(X)

        errors = np.abs(actual - predicted)

        # 90th percentile absolute prediction error
        error_margin = float(np.quantile(errors, 0.90))

        REPORT.append({
            "Task": task,
            "Horizon": horizon,
            "Calibration": "90% absolute error margin",
            "Value": error_margin
        })

        print(f"90% error margin: +/- {error_margin:.4f}")


# Classification confidence calibration
CLASSIFICATION_TASKS = {
    "congestion": "congestion_level",
    "accident": "accident_risk"
}

for task, prefix in CLASSIFICATION_TASKS.items():

    for minutes in HORIZONS:

        horizon = f"{minutes}min"
        print(f"\n{task.upper()} - {horizon}")

        target = f"{prefix}_{horizon}_target"

        test = pd.read_csv(
            f"data/processed/{prefix}_{horizon}_test.csv"
        )

        if task == "congestion":
            model_path = (
                f"models/congestion_random_forest_{horizon}.joblib"
            )
        else:
            model_path = (
                f"models/accident_xgboost_{horizon}.joblib"
            )

        model, saved_features, encoder = load_model(model_path)

        X = get_features(test, target, saved_features)

        actual = test[target].values

        if encoder is not None:
            actual = encoder.transform(actual)

        probabilities = model.predict_proba(X)
        confidence = probabilities.max(axis=1)
        predictions = model.predict(X)

        accuracy = accuracy_score(actual, predictions)

        # Group predictions into confidence bands
        bins = [0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
        labels = [
            "Below 50%",
            "50-60%",
            "60-70%",
            "70-80%",
            "80-90%",
            "90-100%"
        ]

        confidence_groups = pd.cut(
            confidence,
            bins=bins,
            labels=labels,
            include_lowest=True
        )

        calibration = pd.DataFrame({
            "confidence_band": confidence_groups,
            "correct": (predictions == actual).astype(int)
        })

        grouped = calibration.groupby(
            "confidence_band",
            observed=False
        ).agg(
            samples=("correct", "count"),
            observed_accuracy=("correct", "mean")
        ).reset_index()

        for _, row in grouped.iterrows():
            REPORT.append({
                "Task": task,
                "Horizon": horizon,
                "Calibration": str(row["confidence_band"]),
                "Value": row["observed_accuracy"],
                "Samples": row["samples"]
            })

        print(f"Overall accuracy: {accuracy:.4f}")
        print(grouped.to_string(index=False))


results = pd.DataFrame(REPORT)

results.to_csv(
    "reports/confidence_calibration.csv",
    index=False
)

print("\n========== CALIBRATION COMPLETE ==========")
print("Saved: reports/confidence_calibration.csv")
print("Existing trained models were not modified.")
