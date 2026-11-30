# FlowCast Model Card

## Model Information

- **Task:** Accident
- **Model:** Corrected XGBoost Classifier
- **Forecast Horizon:** 30 minutes
- **Model File:** `models/accident_xgboost_corrected_30min.joblib`
- **Evaluation Source:** `reports/accident_corrected_model_comparison.csv`

## Intended Use

This model is part of FlowCast, a traffic forecasting
and analysis system covering 25 road segments.

It is intended for experimental traffic forecasting,
congestion classification, or accident-risk analysis
for the specified forecast horizon.

## Evaluation Results

| Metric | Result |
|---|---:|
| roc_auc | 0.5560 |
| pr_auc | 0.0150 |
| precision | 0.0165 |
| recall | 0.2400 |
| f1 | 0.0308 |
| features | 33.0000 |
| model_path | models/accident_xgboost_corrected_30min.joblib |

## Limitations

- Performance depends on data quality and coverage.
- Evaluation uses the existing test dataset.
- Results may vary across roads, weather conditions and time periods.
- Accident-risk estimates are experimental and should not be treated as operational warnings.
- These results do not establish real-world reliability.

## Reproducibility

- **Project:** FlowCast
- **Forecast horizon:** 30 minutes
- **Evaluation source:** `reports/accident_corrected_model_comparison.csv`
- **Retraining:** Not performed by this generator.

