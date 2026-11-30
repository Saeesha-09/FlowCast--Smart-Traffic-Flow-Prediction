
import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

HORIZONS = [30, 60, 90, 120]
RESULTS = []

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

print("FLOWCAST - MULTI-HORIZON CONGESTION TRAINING")

for minutes in HORIZONS:

    horizon = f"{minutes}min"
    print(f"\n========== {horizon.upper()} ==========")

    train = pd.read_csv(
        f"data/processed/congestion_level_{horizon}_train.csv"
    )
    test = pd.read_csv(
        f"data/processed/congestion_level_{horizon}_test.csv"
    )

    target_col = f"congestion_level_{horizon}_target"

    excluded = ["road_id", "datetime", target_col]
    features = [c for c in train.columns if c not in excluded]

    X_train = train[features]
    X_test = test[features]

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train[target_col])
    y_test = encoder.transform(test[target_col])

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    print("Training...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=range(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0
    ))

    joblib.dump(
        {
            "model": model,
            "encoder": encoder,
            "features": features
        },
        f"models/congestion_random_forest_{horizon}.joblib"
    )

    RESULTS.append({
        "Horizon": horizon,
        "Accuracy": accuracy,
        "Macro_F1": macro_f1
    })

print("\n========== FINAL COMPARISON ==========")

results = pd.DataFrame(RESULTS)
print(results.to_string(index=False))

results.to_csv(
    "reports/congestion_horizon_comparison.csv",
    index=False
)

print("\nSaved comparison to reports/congestion_horizon_comparison.csv")
