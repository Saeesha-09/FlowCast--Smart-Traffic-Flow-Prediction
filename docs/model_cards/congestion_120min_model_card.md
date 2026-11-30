# FlowCast Model Card

## Model Information

- **Task:** Congestion
- **Model:** Random Forest Classifier
- **Forecast Horizon:** 120 minutes
- **Model File:** `models/congestion_random_forest_120min.joblib`
- **Evaluation Source:** `reports/congestion_horizon_comparison.csv`

## Intended Use

This model is part of FlowCast, a traffic forecasting
and analysis system covering 25 road segments.

It is intended for experimental traffic forecasting,
congestion classification, or accident-risk analysis
for the specified forecast horizon.

## Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy | 0.8362 |
| Macro_F1 | 0.7345 |

## Limitations

- Performance depends on data quality and coverage.
- Evaluation uses the existing test dataset.
- Results may vary across roads, weather conditions and time periods.
- Accident-risk estimates are experimental and should not be treated as operational warnings.
- These results do not establish real-world reliability.

## Reproducibility

- **Project:** FlowCast
- **Forecast horizon:** 120 minutes
- **Evaluation source:** `reports/congestion_horizon_comparison.csv`
- **Retraining:** Not performed by this generator.

