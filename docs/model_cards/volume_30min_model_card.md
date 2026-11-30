# FlowCast Model Card

## Model Information

- **Task:** Volume
- **Model:** XGBoost Regressor
- **Forecast Horizon:** 30 minutes
- **Model File:** `models/volume_xgboost_30min.joblib`
- **Evaluation Source:** `reports/volume_horizon_comparison.csv`

## Intended Use

This model is part of FlowCast, a traffic forecasting
and analysis system covering 25 road segments.

It is intended for experimental traffic forecasting,
congestion classification, or accident-risk analysis
for the specified forecast horizon.

## Evaluation Results

| Metric | Result |
|---|---:|
| MAE | 46.9356 |
| RMSE | 65.5346 |
| MAPE | 12.3654 |

## Limitations

- Performance depends on data quality and coverage.
- Evaluation uses the existing test dataset.
- Results may vary across roads, weather conditions and time periods.
- Accident-risk estimates are experimental and should not be treated as operational warnings.
- These results do not establish real-world reliability.

## Reproducibility

- **Project:** FlowCast
- **Forecast horizon:** 30 minutes
- **Evaluation source:** `reports/volume_horizon_comparison.csv`
- **Retraining:** Not performed by this generator.

