# FlowCast Model Card

## Model Information

- **Task:** Travel Time
- **Model:** Random Forest Regressor
- **Forecast Horizon:** 90 minutes
- **Model File:** `models/travel_time_random_forest_90min.joblib`
- **Evaluation Source:** `reports/travel_time_horizon_comparison.csv`

## Intended Use

This model is part of FlowCast, a traffic forecasting
and analysis system covering 25 road segments.

It is intended for experimental traffic forecasting,
congestion classification, or accident-risk analysis
for the specified forecast horizon.

## Evaluation Results

| Metric | Result |
|---|---:|
| MAE | 0.5798 |
| RMSE | 1.3157 |

## Limitations

- Performance depends on data quality and coverage.
- Evaluation uses the existing test dataset.
- Results may vary across roads, weather conditions and time periods.
- Accident-risk estimates are experimental and should not be treated as operational warnings.
- These results do not establish real-world reliability.

## Reproducibility

- **Project:** FlowCast
- **Forecast horizon:** 90 minutes
- **Evaluation source:** `reports/travel_time_horizon_comparison.csv`
- **Retraining:** Not performed by this generator.

