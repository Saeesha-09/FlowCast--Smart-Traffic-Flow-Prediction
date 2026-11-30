# FlowCast Model Card

## Model Information

- **Task:** Speed
- **Model:** XGBoost Regressor
- **Forecast Horizon:** 120 minutes
- **Model File:** `models/speed_xgboost_120min.joblib`
- **Evaluation Source:** `reports/speed_horizon_comparison.csv`

## Intended Use

This model is part of FlowCast, a traffic forecasting
and analysis system covering 25 road segments.

It is intended for experimental traffic forecasting,
congestion classification, or accident-risk analysis
for the specified forecast horizon.

## Evaluation Results

| Metric | Result |
|---|---:|
| MAE | 2.9285 |
| RMSE | 3.7899 |
| MAPE | 9.1378 |

## Limitations

- Performance depends on data quality and coverage.
- Evaluation uses the existing test dataset.
- Results may vary across roads, weather conditions and time periods.
- Accident-risk estimates are experimental and should not be treated as operational warnings.
- These results do not establish real-world reliability.

## Reproducibility

- **Project:** FlowCast
- **Forecast horizon:** 120 minutes
- **Evaluation source:** `reports/speed_horizon_comparison.csv`
- **Retraining:** Not performed by this generator.

