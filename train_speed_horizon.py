
import os
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

INPUT = "data/processed/flowcast_features.csv"

HORIZONS = [30, 60, 90, 120]

TARGET_COLUMN = "avg_speed"

EXCLUDED = [
    "road_name", "latitude", "longitude",
    "weather_station_id", "datetime",
    "next_traffic_volume", "next_congestion_level",
    "next_travel_time", "accident_risk"
]

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

print("FLOWCAST - MULTI-HORIZON SPEED TRAINING")

df = pd.read_csv(INPUT)
df["datetime"] = pd.to_datetime(df["datetime"])

df = df.sort_values(
    ["road_id", "datetime"]
).reset_index(drop=True)

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        f"Missing column: {TARGET_COLUMN}. "
        f"Available columns: {df.columns.tolist()}"
    )

# Prepare current features
features = df.drop(
    columns=EXCLUDED,
    errors="ignore"
)

features = features.select_dtypes(include="number")

base = pd.concat(
    [df[["road_id", "datetime"]], features],
    axis=1
)

cutoff = df["datetime"].quantile(0.80)

# Future speed lookup
future = df[
    ["road_id", "datetime", TARGET_COLUMN]
].copy()

results = []

for minutes in HORIZONS:

    horizon = f"{minutes}min"

    print(f"\n========== {horizon.upper()} ==========")

    future_data = future.copy()

    future_data["datetime"] = (
        future_data["datetime"]
        - pd.Timedelta(minutes=minutes)
    )

    future_data = future_data.rename(
        columns={
            TARGET_COLUMN: f"speed_{horizon}_target"
        }
    )

    target_col = f"speed_{horizon}_target"

    data = base.merge(
        future_data,
        on=["road_id", "datetime"],
        how="inner"
    )

    data = data.dropna(subset=[target_col])

    # Save generated dataset
    data.to_csv(
        f"data/processed/speed_{horizon}.csv",
        index=False
    )

    target_datetime = (
        data["datetime"] + pd.Timedelta(minutes=minutes)
    )

    train = data.loc[target_datetime <= cutoff]
    test = data.loc[target_datetime > cutoff]

    train.to_csv(
        f"data/processed/speed_{horizon}_train.csv",
        index=False
    )

    test.to_csv(
        f"data/processed/speed_{horizon}_test.csv",
        index=False
    )

    excluded = ["road_id", "datetime", target_col]

    model_features = [
        col for col in train.columns
        if col not in excluded
    ]

    X_train = train[model_features]
    y_train = train[target_col]

    X_test = test[model_features]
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

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    nonzero = y_test != 0

    mape = (
        np.mean(
            np.abs(
                (y_test[nonzero] - predictions[nonzero])
                / y_test[nonzero]
            )
        ) * 100
        if nonzero.any() else np.nan
    )

    joblib.dump(
        {
            "model": model,
            "features": model_features
        },
        f"models/speed_xgboost_{horizon}.joblib"
    )

    results.append({
        "Horizon": horizon,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    })

    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAPE: {mape:.2f}%")

print("\n========== FINAL COMPARISON ==========")

results = pd.DataFrame(results)

print(results.to_string(index=False))

results.to_csv(
    "reports/speed_horizon_comparison.csv",
    index=False
)

print("\nAll speed models trained and saved successfully.")
