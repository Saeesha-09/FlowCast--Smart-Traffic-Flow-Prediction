
import os
import pandas as pd

os.makedirs("docs/model_cards", exist_ok=True)

REPORTS = {
    "volume": "reports/volume_horizon_comparison.csv",
    "speed": "reports/speed_horizon_comparison.csv",
    "travel_time": "reports/travel_time_horizon_comparison.csv",
    "congestion": "reports/congestion_horizon_comparison.csv",
    "accident": "reports/accident_corrected_model_comparison.csv",
    "svm": "reports/svm_baseline_comparison.csv"
}

MODEL_TYPES = {
    "volume": "XGBoost Regressor",
    "speed": "XGBoost Regressor",
    "travel_time": "Random Forest Regressor",
    "congestion": "Random Forest Classifier",
    "accident": "Corrected XGBoost Classifier",
    "svm_congestion": "Linear Support Vector Machine",
    "svm_accident": "Linear Support Vector Machine"
}

created = 0

print("\n========== FLOWCAST MODEL CARDS ==========\n")

for report_name, report_path in REPORTS.items():

    if not os.path.exists(report_path):
        print("SKIPPED:", report_path)
        continue

    df = pd.read_csv(report_path)

    for _, row in df.iterrows():

        horizon_value = row.get("horizon", row.get("Horizon"))

        if pd.isna(horizon_value):
            continue

        # Handle both 30 and 30min formats.
        horizon = int(str(horizon_value).lower().replace("min", "").strip())

        if report_name == "svm":

            task_value = str(row.get("task", "")).lower()

            if task_value == "congestion":
                category = "svm_congestion"
            elif task_value == "accident":
                category = "svm_accident"
            else:
                continue

        else:
            category = report_name

        model_type = MODEL_TYPES.get(category, category)

        model_files = {
            "volume": f"models/volume_xgboost_{horizon}min.joblib",
            "speed": f"models/speed_xgboost_{horizon}min.joblib",
            "travel_time": f"models/travel_time_random_forest_{horizon}min.joblib",
            "congestion": f"models/congestion_random_forest_{horizon}min.joblib",
            "accident": f"models/accident_xgboost_corrected_{horizon}min.joblib",
            "svm_congestion": f"models/congestion_svm_{horizon}min.joblib",
            "svm_accident": f"models/accident_svm_{horizon}min.joblib"
        }

        model_file = model_files.get(category, "Unknown")

        metrics = []

        for column, value in row.items():

            if column in ["task", "horizon", "Horizon"]:
                continue

            if pd.isna(value):
                continue

            if isinstance(value, (int, float)):
                metrics.append(f"| {column} | {value:.4f} |")
            else:
                metrics.append(f"| {column} | {value} |")

        card = f"""# FlowCast Model Card

## Model Information

- **Task:** {category.replace('_', ' ').title()}
- **Model:** {model_type}
- **Forecast Horizon:** {horizon} minutes
- **Model File:** `{model_file}`
- **Evaluation Source:** `{report_path}`

## Intended Use

This model is part of FlowCast, a traffic forecasting
and analysis system covering 25 road segments.

It is intended for experimental traffic forecasting,
congestion classification, or accident-risk analysis
for the specified forecast horizon.

## Evaluation Results

| Metric | Result |
|---|---:|
{chr(10).join(metrics)}

## Limitations

- Performance depends on data quality and coverage.
- Evaluation uses the existing test dataset.
- Results may vary across roads, weather conditions and time periods.
- Accident-risk estimates are experimental and should not be treated as operational warnings.
- These results do not establish real-world reliability.

## Reproducibility

- **Project:** FlowCast
- **Forecast horizon:** {horizon} minutes
- **Evaluation source:** `{report_path}`
- **Retraining:** Not performed by this generator.

"""

        filename = f"{category}_{horizon}min_model_card.md"
        output_path = os.path.join("docs/model_cards", filename)

        with open(output_path, "w", encoding="utf-8") as file:
            file.write(card)

        created += 1
        print("Created:", output_path)

print("\n========== COMPLETE ==========")
print("Model cards generated:", created)
print("Location: docs/model_cards/")
