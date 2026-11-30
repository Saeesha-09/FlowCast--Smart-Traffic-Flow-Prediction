
import os
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

HORIZONS = [30, 60, 90, 120]
TARGET = "traffic_volume"

RESULTS = []

print("FLOWCAST - MULTI-HORIZON VOLUME TRAINING")

for minutes in HORIZONS:

    horizon = f"{minutes}min"
    print(f"\n========== {horizon.upper()} ==========")

    train_path = f"data/processed/{TARGET}_{horizon}_train.csv"
    test_path = f"data/processed/{TARGET}_{horizon}_test.csv"

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    target_col = f"{TARGET}_{horizon}_target"

    excluded = ["road_id", "datetime", target_col]

    features = [
        col for col in train.columns
        if col not in excluded
    ]

    X_train = train[features]
    y_train = train[target_col]

    X_test = test[features]
    y_test = test[target_col]

    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    print("Training...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    nonzero = y_test != 0
    mape = np.mean(
        np.abs((y_test[nonzero] - predictions[nonzero]) / y_test[nonzero])
    ) * 100

    RESULTS.append({
        "Horizon": horizon,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    })

    os.makedirs("models", exist_ok=True)
    model_path = f"models/volume_xgboost_{horizon}.joblib"

    import joblib
    joblib.dump(model, model_path)

    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAPE: {mape:.2f}%")
    print("Saved:", model_path)

print("\n========== FINAL COMPARISON ==========")

results = pd.DataFrame(RESULTS)
print(results.to_string(index=False))

os.makedirs("reports", exist_ok=True)
results.to_csv("reports/volume_horizon_comparison.csv", index=False)

print("\nComparison saved to reports/volume_horizon_comparison.csv")
