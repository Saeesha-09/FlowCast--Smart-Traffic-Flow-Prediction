
import os
import joblib
import pandas as pd
import numpy as np

from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

print("\n========== FLOWCAST - CORRECTED ACCIDENT MODEL TRAINING ==========\n")

results = []

for horizon in [30, 60, 90, 120]:

    print(f"\n========== {horizon} MINUTES ==========")

    train_path = (
        f"data/processed/accident_risk_{horizon}min_train_corrected.csv"
    )
    test_path = (
        f"data/processed/accident_risk_{horizon}min_test_corrected.csv"
    )

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    target_col = f"accident_risk_{horizon}min_target"

    # Exclude identifiers, target columns and future leakage
    excluded = {
        "road_id",
        "datetime",
        "future_datetime",
        "next_accident_count"
    }

    excluded.update(
        col for col in train.columns
        if col.endswith("_target")
    )

    features = [
        col for col in train.select_dtypes(include=np.number).columns
        if col not in excluded
        and col in test.columns
        and train[col].nunique(dropna=True) > 1
    ]

    X_train = train[features].copy()
    X_test = test[features].copy()

    y_train = train[target_col].astype(int)
    y_test = test[target_col].astype(int)

    # Fill missing values using training medians only
    medians = X_train.median().fillna(0)

    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    positive = int(y_train.sum())
    negative = len(y_train) - positive

    scale_weight = negative / max(positive, 1)

    print("Training records:", len(X_train))
    print("Test records:", len(X_test))
    print("Features:", len(features))
    print("Training positives:", positive)
    print("Training negatives:", negative)

    print("\nTraining corrected XGBoost model...")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    roc_auc = roc_auc_score(y_test, probabilities)
    pr_auc = average_precision_score(y_test, probabilities)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    matrix = confusion_matrix(y_test, predictions)

    print("\n--- RESULTS ---")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    # Save as new models; original models remain untouched
    model_path = (
        f"models/accident_xgboost_corrected_{horizon}min.joblib"
    )

    joblib.dump(
        {
            "model": model,
            "features": features,
            "medians": medians
        },
        model_path
    )

    results.append({
        "horizon": horizon,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "features": len(features),
        "model_path": model_path
    })

    print("\nSaved:", model_path)

# Save comparison report
report = pd.DataFrame(results)

report.to_csv(
    "reports/accident_corrected_model_comparison.csv",
    index=False
)

print("\nFINAL COMPARISON")
print(report.to_string(index=False))

print("\nSaved: reports/accident_corrected_model_comparison.csv")
print("\nTRAINING COMPLETE")